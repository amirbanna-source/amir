import sys, hashlib, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, roc_auc_score, average_precision_score, classification_report, log_loss
from study_split import read_split, SPLIT_SHA
from run_matched_cnn import resolve_real_images
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
out=Path('/kaggle/working/final_test_results'); out.mkdir(exist_ok=False)
assert tf.__version__=='2.20.0'
cohort=read_split(root/'isic2019_binary_split.csv')
images=Path(sys.argv[1])
_, fingerprint=resolve_real_images(images,cohort[cohort.split.isin(['train','val'])])
assert fingerprint=='16ac912e9965ca7605773ca3768523b6e4f2310083b86646f0c600d910347066', 'Original data mismatch'
test,test_hash=resolve_real_images(images,cohort[cohort.split=='test'])
test=test.sort_values('image_id').reset_index(drop=True)
assert len(test)==352 and test.target.value_counts().to_dict()=={0:177,1:175}
def load(path,target):
    x=tf.io.decode_image(tf.io.read_file(path),channels=3,expand_animations=False)
    x.set_shape([None,None,3])
    return tf.cast(tf.image.resize(x,[128,128]),tf.float32)/255.,target
opts=tf.data.Options(); opts.experimental_deterministic=True
ds=tf.data.Dataset.from_tensor_slices((test.path.astype(str).to_numpy(),test.target.to_numpy('int32'))).map(load,num_parallel_calls=tf.data.AUTOTUNE).with_options(opts).batch(32).prefetch(tf.data.AUTOTUNE)
y=test.target.to_numpy('int32'); rows=[]
metadata=pd.read_csv(root/'validation_reference.csv')
for condition in ['real_only','real_gan','real_gan_conventional']:
    for seed in [42,43,44]:
        ref=metadata[(metadata.condition==condition)&(metadata.seed==seed)].iloc[0]
        assert ref.split_fingerprint==SPLIT_SHA and ref.real_inputs_sha256==fingerprint and ref.threshold==0.5
        path=root/'models'/f'{condition}_seed{seed}.keras'
        tf.keras.backend.clear_session()
        model=tf.keras.models.load_model(path,compile=False)
        score=model.predict(ds,verbose=0).reshape(-1)
        assert score.shape==y.shape and np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
        pred=(score>=0.5).astype('int32'); cm=confusion_matrix(y,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
        row=dict(condition=condition,seed=seed,selected_epoch=int(ref.selected_epoch),threshold=0.5,test_size=len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',labels=[0,1],zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),malignant_sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),roc_auc=roc_auc_score(y,score),average_precision=average_precision_score(y,score),test_log_loss=log_loss(y,score,labels=[0,1]),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),split_fingerprint=SPLIT_SHA,test_inputs_sha256=test_hash)
        rows.append(row); name=f'{condition}_seed{seed}'
        p=test[['image_id','original_label','label','group','target']].copy(); p['malignant_probability']=score; p['prediction']=pred; p.to_csv(out/f'{name}_predictions.csv',index=False)
        pd.DataFrame(cm,index=['benign','malignant'],columns=['benign','malignant']).to_csv(out/f'{name}_confusion_matrix.csv')
        (out/f'{name}_classification_report.json').write_text(json.dumps(classification_report(y,pred,labels=[0,1],target_names=['benign','malignant'],output_dict=True,zero_division=0),indent=2))
        fig,ax=plt.subplots(figsize=(4.5,4)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Benign','Malignant'],yticklabels=['Benign','Malignant'],xlabel='Predicted',ylabel='Actual',title=f'{condition} | seed {seed}')
        for i in range(2):
            for j in range(2): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(out/f'{name}_confusion_matrix.png',dpi=180); plt.close(fig)
        print(name, 'macro F1',row['macro_f1'],flush=True)
results=pd.DataFrame(rows); assert len(results)==9
results.to_csv(out/'test_results_per_seed.csv',index=False)
metrics=['accuracy','macro_f1','balanced_accuracy','malignant_sensitivity','specificity','roc_auc','average_precision','test_log_loss']
results.groupby('condition')[metrics].agg(['mean','std']).to_csv(out/'test_summary_mean_sd.csv')
(out/'protocol.json').write_text(json.dumps(dict(tensorflow=tf.__version__,threshold=0.5,test_size=352,split_fingerprint=SPLIT_SHA,test_inputs_sha256=test_hash,training_validation_inputs_sha256=fingerprint,preprocessing='RGB decode; bilinear resize 128x128; divide by 255',no_retraining=True),indent=2))
print(shutil.make_archive('/kaggle/working/Matched_Final_Test_Results','zip',out))
