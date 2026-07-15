import os

train_path  = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/TF_Flowers_8level_shuffled_train.txt"
test_path   = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/TF_Flowers_8level_shuffled_test.txt"
output_path="./TF_Flowers_8level_shuffled"

os.makedirs(output_path, exist_ok=True)

seed = 42

model_config={
          "rf":[[100,2],[100,5],[100,10],[200,10],[300,10],[400,10],[100,15],[200,15],[300,15],[400,15]],  \
     "xgboost":[[100,2],[100,5],[100,10],[200,10],[300,10],[400,10],[100,15],[200,15],[300,15],[400,15]], \
    "catboost":[[100,2],[100,5],[100,10],[200,10],[300,10],[400,10],[100,15],[200,15],[300,15],[400,15]],  \
    "lightgbm":[[100,2],[100,5],[100,10],[200,10],[300,10],[400,10],[100,15],[200,15],[300,15],[400,15]], \
    }