import os

import config as C
import utils as U


def run_one_train_size(train_size, test_xx, test_yy):
    train_dir = C.DATA_DIR / f"train_{train_size}"
    result_dir = C.RESULTS_DIR / f"results_{train_size}"
    os.makedirs(result_dir, exist_ok=True)

    print(f"\n========== train_{train_size} ==========")
    train_xx, train_yy = U.load_image_folder(train_dir)
    feature_groups, group_path = U.get_or_create_groups(
        feature_num=C.FEATURE_NUM,
        train_size=train_size,
        groups_dir=C.GROUPS_DIR,
        min_group_size=C.RANDOM_GROUP_MIN_SIZE,
        max_group_size=C.RANDOM_GROUP_MAX_SIZE,
        seed=C.seed,
    )
    print(f"Using {len(feature_groups)} feature groups from {group_path}")

    for model_name, conf in C.cgmlp_config.items():
        print(f"\n----- {model_name} on train_{train_size} -----")
        U.set_seed(C.seed)

        train_x, test_x = U.preprocess_mlp(train_xx, test_xx)
        train_loader, test_loader = U.create_dataloader(
            train_x,
            train_yy,
            test_x,
            test_yy,
            batch_size=conf["batch_size"],
        )

        cgmlp, num_params, model_structure = U.build_cgmlp(
            feature_groups=feature_groups,
            classifier_hidden_layers=conf["classifier_hidden_layers"],
            output_size=C.CLASS_NUM,
            activation=conf["activation"],
            dropout=conf["dropout"],
            group_hidden_size=C.GROUP_HIDDEN_SIZE,
            group_output_size=C.GROUP_OUTPUT_SIZE,
            device=C.device,
        )

        history, test_metrics_dict = U.train_test_one(
            train_loader=train_loader,
            test_loader=test_loader,
            model=cgmlp,
            epochs=conf["epochs"],
            lr=conf["learning_rate"],
        )
        mean, std = U.calc_last10_stats(history)

        result = {
            "train_size": train_size,
            "test_size": len(test_yy),
            "model_name": model_name,
            "model_config": conf,
            "group_file": str(group_path),
            "group_num": len(feature_groups),
            "group_method": C.GROUP_METHOD,
            "random_group_min_size": C.RANDOM_GROUP_MIN_SIZE,
            "random_group_max_size": C.RANDOM_GROUP_MAX_SIZE,
            "history": history,
            "test_metrics": test_metrics_dict,
            "last10_mean_acc": mean,
            "last10_std_acc": std,
            "seed": C.seed,
            "num_params": num_params,
            "cgmlp_structure": model_structure,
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

