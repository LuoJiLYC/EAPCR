import config as C
import utils as U
import json
import numpy as np
import os

train_path = C.train_path
test_path=C.test_path
output_path=C.output_path

X_train, y_train, label2id ,feature_num= U.load_data_train(train_path)
X_test, y_test = U.load_data_test(test_path,label2id)


model_config=C.model_config




for modelname,conf in model_config.items():
    for n_estimators, depth in conf:
        this_model=modelname+"_%s_%s"%(n_estimators,depth)
        print(this_model)
        if modelname=="rf":
            model,total_params=U.build_rf(n_estimators,depth,feature_num)
        if modelname=="xgboost":
            model,total_params=U.build_xgboost(n_estimators,depth,feature_num)
        if modelname=="catboost":
            model,total_params=U.build_catboost(n_estimators,depth,feature_num)
        if modelname=="lightgbm":
            model,total_params=U.build_lightgbm(n_estimators,depth,feature_num)
        metrics=U.train_test_one(X_train, y_train, X_test, y_test, model, total_params)
        
        serializable = {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray):
                serializable[k] = v.tolist()
            else:
                serializable[k] = v

        full_path = os.path.join(output_path, this_model)
        U.dump_json(serializable, full_path)