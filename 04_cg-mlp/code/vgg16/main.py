import os

import config as C
import utils as U


def run_one_seed(train_size, seed):
    train_dir = C.DATA_DIR / f"train_{train_size}"
    result_dir = C.RESULTS_DIR / f"results_{train_size}" / f"seed_{seed}"
    os.makedirs(result_dir, exist_ok=True)

    print(f"\n========== train_{train_size} | seed_{seed} ==========")
    U.set_seed(seed)

    for model_name, conf in C.vgg16_config.items():
        print(f"\n----- {model_name} on train_{train_size}, seed={seed} -----")
        train_loader, test_loader, class_names = U.create_dataloaders(
            train_dir=train_dir,
            test_dir=C.TEST_DIR,
            batch_size=conf["batch_size"],
            image_size=C.IMAGE_SIZE,
            mean=C.IMAGE_MEAN,
            std=C.IMAGE_STD,
        )

        vgg16, num_params, model_structure = U.build_vgg16(
            output_size=C.CLASS_NUM,
            device=C.device,
        )

        history, test_metrics_dict = U.train_test_one(
            train_loader=train_loader,
            test_loader=test_loader,
            model=vgg16,
            epochs=conf["epochs"],
            lr=conf["learning_rate"],
            weight_decay=conf["weight_decay"],
        )
        mean, std = U.calc_last10_stats(history)

        result = {
            "train_size": train_size,
            "test_size": len(test_loader.dataset),
            "seed": seed,
            "model_name": model_name,
            "model_config": conf,
            "class_names": class_names,
            "history": history,
            "test_metrics": test_metrics_dict,
            "last10_mean_acc": mean,
            "last10_std_acc": std,
            "num_params": num_params,
            "vgg16_structure": model_structure,
        }

        full_path = os.path.join(result_dir, model_name)
        U.dump_json(result, full_path)
        with open(f"{full_path}_structure.txt", "w", encoding="utf-8") as f:
            f.write(model_structure)



def main():
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    print(f"Device: {C.device}")
    print(f"Loading test set: {C.TEST_DIR}")
    print(f"Seeds: {C.SEEDS}")

    for train_size in C.TRAIN_SIZES:
        for seed in C.SEEDS:
            run_one_seed(train_size, seed)


if __name__ == "__main__":
    main()
