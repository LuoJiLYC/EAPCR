import os

import config as C
import utils as U


def run_one_train_size(train_size, test_xx, test_yy):
    train_dir = C.DATA_DIR / f"train_{train_size}"
    result_dir = C.RESULTS_DIR / f"results_{train_size}"
    os.makedirs(result_dir, exist_ok=True)

    print(f"\n========== train_{train_size} ==========")
    train_xx, train_yy = U.load_image_folder(train_dir)

    for model_name, conf in C.eapcr_config.items():
        print(f"\n----- {model_name} on train_{train_size} -----")
        U.set_seed(C.seed)

        train_x, test_x = U.preprocess_eapcr(train_xx, test_xx)
        train_loader, test_loader = U.create_dataloader(
            train_x,
            train_yy,
            test_x,
            test_yy,
            batch_size=conf["batch_size"],
        )
        num_embed = int(train_x.max()) + 1

        eapcr, num_params, model_structure = U.build_eapcr(
            num_embed=num_embed,
            num_features=C.FEATURE_NUM,
            class_num=C.CLASS_NUM,
            device=C.device,
            embed_dim=conf["embed_dim"],
            atten_activation=conf["atten_activation"],
            conv_channels=conf["conv_channels"],
            conv_kernel_size=conf["conv_kernel_size"],
            conv_stride=conf["conv_stride"],
            conv_padding=conf["conv_padding"],
            batchnorm=conf["batchnorm"],
            cnn_activation=conf["cnn_activation"],
            pool_kernel_size=conf["pool_kernel_size"],
            pool_stride=conf["pool_stride"],
            cnn_dropout=conf["cnn_dropout"],
            res_hidden=conf["res_hidden"],
            res_activation=conf["res_activation"],
            res_dropout=conf["res_dropout"],
            cls_hidden=conf["cls_hidden"],
            cls_activation=conf["cls_activation"],
            cls_dropout=conf["cls_dropout"],
        )

        history, test_metrics_dict = U.train_test_one(
            train_loader=train_loader,
            test_loader=test_loader,
            model=eapcr,
            epochs=conf["epochs"],
            lr=conf["learning_rate"],
        )
        mean, std = U.calc_last10_stats(history)

        result = {
            "train_size": train_size,
            "test_size": len(test_yy),
            "model_name": model_name,
            "model_config": conf,
            "history": history,
            "test_metrics": test_metrics_dict,
            "last10_mean_acc": mean,
            "last10_std_acc": std,
            "seed": C.seed,
            "num_params": num_params,
            "eapcr_structure": model_structure,
        }

        full_path = os.path.join(result_dir, model_name)
        U.dump_json(result, full_path)
        with open(f"{full_path}_structure.txt", "w", encoding="utf-8") as f:
            f.write(model_structure)



def main():
    U.set_seed(C.seed)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)

    print(f"Device: {C.device}")
    print(f"Loading test set: {C.TEST_DIR}")
    test_xx, test_yy = U.load_image_folder(C.TEST_DIR)

    for train_size in C.TRAIN_SIZES:
        run_one_train_size(train_size, test_xx, test_yy)


if __name__ == "__main__":
    main()


