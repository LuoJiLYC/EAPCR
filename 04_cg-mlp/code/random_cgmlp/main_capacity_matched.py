import argparse
import os

import numpy as np

import config as C
import utils as U


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one Random CG-MLP baseline at the mean capacity of six dependence-based CG-MLPs."
    )
    parser.add_argument(
        "--train-sizes",
        nargs="+",
        type=int,
        choices=C.TRAIN_SIZES,
        default=C.TRAIN_SIZES,
    )
    return parser.parse_args()


def reference_paths(train_size):
    return [
        C.REFERENCE_GROUP_DIRS[method] / f"train_{train_size}_{method}_0.5_cls.txt"
        for method in C.REFERENCE_METHODS
    ]


def run_one_train_size(train_size, test_xx, test_yy):
    train_dir = C.DATA_DIR / f"train_{train_size}"
    result_dir = C.CAPACITY_MATCHED_RESULTS_DIR / f"results_{train_size}"
    os.makedirs(result_dir, exist_ok=True)

    output_group_path = (
        C.CAPACITY_MATCHED_GROUPS_DIR
        / f"train_{train_size}_mean_capacity_random_seed{C.seed + train_size}_cls.txt"
    )

    print(f"\n========== mean-capacity Random CG-MLP, train_{train_size} ==========")
    train_xx, train_yy = U.load_image_folder(train_dir)
    paths = reference_paths(train_size)
    feature_groups, reference_group_sets, capacity, group_path = (
        U.get_or_create_capacity_matched_groups(
            reference_group_paths=paths,
            output_group_path=output_group_path,
            feature_num=C.FEATURE_NUM,
            seed=C.seed + train_size,
        )
    )
    print(
        f"Using {len(feature_groups)} random overlapping groups, "
        f"total memberships={sum(len(group) for group in feature_groups)}"
    )

    for model_name, conf in C.cgmlp_config.items():
        print(f"\n----- {model_name}, train_{train_size} -----")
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

        reference_num_params = []
        for reference_groups in reference_group_sets:
            reference_model, num_params, _ = U.build_cgmlp(
                feature_groups=reference_groups,
                classifier_hidden_layers=conf["classifier_hidden_layers"],
                output_size=C.CLASS_NUM,
                activation=conf["activation"],
                dropout=conf["dropout"],
                group_hidden_size=C.GROUP_HIDDEN_SIZE,
                group_output_size=C.GROUP_OUTPUT_SIZE,
                device=C.device,
            )
            reference_num_params.append(num_params)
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
        mean_reference_num_params = float(np.mean(reference_num_params))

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
            "reference_methods": C.REFERENCE_METHODS,
            "reference_group_files": [str(path) for path in paths],
            "group_file": str(group_path),
            "group_num": len(feature_groups),
            "group_sizes": [len(group) for group in feature_groups],
            "total_group_memberships": sum(len(group) for group in feature_groups),
            "capacity_target": capacity,
            "randomization": "random_overlapping_groups_at_mean_reference_capacity",
            "randomization_seed": C.seed + train_size,
            "history": history,
            "test_metrics": test_metrics_dict,
            "last10_mean_acc": mean,
            "last10_std_acc": std,
            "training_seed": C.seed,
            "num_params": num_params,
            "reference_num_params": dict(zip(C.REFERENCE_METHODS, reference_num_params)),
            "mean_reference_num_params": mean_reference_num_params,
            "parameter_ratio_to_reference_mean": num_params / mean_reference_num_params,
            "cgmlp_structure": model_structure,
        }

        U.dump_json(result, full_path)
        with open(f"{full_path}_structure.txt", "w", encoding="utf-8") as file:
            file.write(model_structure)


def main():
    args = parse_args()
    U.set_seed(C.seed)
    os.makedirs(C.CAPACITY_MATCHED_RESULTS_DIR, exist_ok=True)
    print(f"Device: {C.device}")
    print(f"Train sizes: {args.train_sizes}")
    print(f"Loading test set: {C.TEST_DIR}")
    test_xx, test_yy = U.load_image_folder(C.TEST_DIR)

    for train_size in args.train_sizes:
        run_one_train_size(train_size, test_xx, test_yy)


if __name__ == "__main__":
    main()
