import os
import random

def create_splits(images_dir, train=320, val=40, test=40, seed=42):
    random.seed(seed)
    images = os.listdir(images_dir)
    random.shuffle(images)
    train_split = images[:train]
    val_split = images[train:train+val]
    test_split = images[train+val:train+val+test]

    os.makedirs('data/splits', exist_ok=True)
    for name, split in zip(['train', 'val', 'test'], [train_split, val_split, test_split]):
        with open(f'data/splits/{name}.txt', 'w') as f:
            f.write('\n'.join(split))
    print("Splitit luotu!")

if __name__ == "__main__":
    create_splits('data/Images')
