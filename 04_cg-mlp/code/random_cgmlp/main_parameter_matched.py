import argparse
import os

import config as C
import utils as U


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Random CG-MLP controls with group topology and parameters matched exactly."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=C.REFERENCE_METHODS,
        default=C.REFERENCE_METHODS,
    )
    parser.add_argument(
        "--train-sizes",
        nargs="+",
        type=int,
        choices=C.TRAIN_SIZES,
        default=C.TRAIN_SIZES,
    )
    return parser.parse_args()


def run_one_train_size(reference_method, train_size, test_xx, test_yy):
    train_dir = C.DATA_DIR / f"train_{train_size}"
    result_dir = C.PARAMETER_MATCHED_RESULTS_DIR / reference_method / f"results_{train_size}"
    os.makedirs(result_dir, exist_ok=True)

    reference_group_path = (
        C.REFERENCE_GROUP_DIRS[reference_method]
        / f"train_{train_size}_{reference_method}_0.5_cls.txt"
    )
    output_group_path = (
        C.PARAMETER_MATCHED_GROUPS_DIR
        / reference_method
        / f"train_{train_size}_{reference_method}_matched_random_seed{C.seed}_cls.txt"
    )

    print(f"\n========== {reference_method}, train_{train_size} ==========")
    train_xx, train_yy = U.load_image_folder(train_dir)
    feature_groups, reference_groups, group_path = U.get_or_create_parameter_matched_groups(
        reference_group_path=reference_group_path,
        output_group_path=output_group_path,
        feature_num=C.FEATURE_NUM,
        seed=C.seed,
    )
    print(f"Using {len(feature_groups)} parameter-matched random groups from {group_path}")

    for model_name, conf in C.cgmlp_config.items():
        print(f"\n----- {model_name} on {reference_method}, train_{train_size} -----")
        full_path = os.path.join(result_dir, model_name)
        if os.path.exists(f"{full_path}.json"):
            print(f"Skipping completed run: {full_path}.json")
            continue

        U.set_seed(C.seed)

        train_x, test_x = U.preprocess_mlp(train_xx, test_xx)
        train_loader, test_loader = U.create_dataloader(
            train_x,
            train_yy,
            test_x,
            test_yy,
            batch_size=conf["batch_size"],
        )

        reference_model, reference_num_params, _ = U.build_cgmlp(
            feature_groups=reference_groups,
            classifier_hidden_layers=conf["classifier_hidden_layers"],
            output_size=C.CLASS_NUM,
            activation=conf["activation"],
            dropout=conf["dropout"],
            group_hidden_size=C.GROUP_HIDDEN_SIZE,
            group_output_size=C.GROUP_OUTPUT_SIZE,
            device=C.device,
        )
        del reference_model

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
        if num_params != reference_num_params:
            raise AssertionError(
                f"Parameter mismatch for {reference_method}/{train_size}/{model_name}: "
                f"random={num_params}, reference={reference_num_params}"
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
            "reference_method": reference_method,
            "reference_group_file": str(reference_group_path),
            "group_file": str(group_path),
            "group_num": len(feature_groups),
            "group_sizes": [len(group) for group in feature_groups],
            "randomization": "global_feature_permutation",
            "randomization_seed": C.seed,
            "history": history,
            "test_metrics": test_metrics_dict,
            "last10_mean_acc": mean,
            "last10_std_acc": std,
            "training_seed": C.seed,
            "num_params": num_params,
            "reference_num_params": reference_num_params,
            "parameter_match_exact": num_params == reference_num_params,
            "cgmlp_structure": model_structure,
        }

        U.dump_json(result, full_path)
        with open(f"{full_path}_structure.txt", "w", encoding="utf-8") as file:
            file.write(model_structure)


def main():
    args = parse_args()
    U.set_seed(C.seed)
    os.makedirs(C.PARAMETER_MATCHED_RESULTS_DIR, exist_ok=True)
    print(f"Device: {C.device}")
    print(f"Methods: {args.methods}")
    print(f"Train sizes: {args.train_sizes}")
    print(f"Loading test set: {C.TEST_DIR}")
    test_xx, test_yy = U.load_image_folder(C.TEST_DIR)

    for reference_method in args.methods:
        for train_size in args.train_sizes:
            run_one_train_size(reference_method, train_size, test_xx, test_yy)


if __name__ == "__main__":
    main()
