import pathlib
import random
import cv2 # pip install opencv-python
import os
import numpy as np

import mylib.imageaugmentation as imgaug

class dataLoad:

    def __init__(self, data_path=None, imageSize=(224, 224), others_path=None, val_split=0.2, test_split=0.15, augmentation_goal=100, folds = None):
        self.data_path = pathlib.Path(data_path)
        self.image_size = imageSize
        self.data = None
        self.classes = None
        self.train_size = 1 - test_split
        self.val_size = val_split
        self.others_path = pathlib.Path(others_path) if others_path else None
        self.augmentation_goal = augmentation_goal
        self.folds = folds
        self.load_classes_files()    


    def get_classes(self, with_other:bool=False) -> list[str]:
        return [cls["name"] for cls in self.classes if cls["type"] == "class" or with_other]


    def get_data(self, convert_to_gray: bool = True, fold = None) -> list[np.ndarray]:
        return self._get_data(convert_to_gray=convert_to_gray, fold=fold)
    

    def get_data_for_class_vs_all(self, 
                                  class_name: str,
                                  LABEL_CLASS: int,
                                  LABEL_OTHER: int,
                                  convert_to_gray: bool = True) -> list[np.ndarray]:
        return self._get_data(class_name,
                              oneVsAll=True,
                              LABEL_CLASS=LABEL_CLASS,
                              LABEL_OTHER=LABEL_OTHER,
                              convert_to_gray=convert_to_gray)


    def load_classes_files(self) -> list[str]:
        class_dirs = [f for f in self.data_path.iterdir() if f.is_dir()]
        self.classes = []
        print("Number of images in  0:          Class  Tot-# Train   Val  Test")
        for i, dir in enumerate(class_dirs):
            cl = self.load_class_files(dir, i)
            self.classes.append(cl)            
        if self.others_path:
            other_cl = self.load_class_files(self.others_path, len(class_dirs), other=True)
            self.classes.append(other_cl)


    def load_class_files(self, dir:pathlib.Path, i:int, other:bool=False) -> dict:
        image_paths = []
        # Get all image files recursively in all subdirectories
        image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff', '*.gif']
        for ext in image_extensions:
            image_paths.extend(dir.rglob(ext))
            image_paths.extend(dir.rglob(ext.upper()))
        image_paths = list(filter(lambda path : path.name.find('-aug.png')<0, list(image_paths)))
        random.shuffle(image_paths)
        train_size = int(len(image_paths) * self.train_size)
        val_size = int(train_size * self.val_size)
        cl = {"label":i,
                "name": dir.name, 
                "path": dir,
                "n_files": len(image_paths),
                "type": "other" if other else "class",
                "files_train": image_paths[:(train_size-val_size)] if self.folds is None else None,
                "files_val": image_paths[(train_size - val_size):train_size] if self.folds is None else None,
                "files_test": image_paths[train_size:]}
        if self.folds is None:
            print(f"Number of images in {cl['label']:>2}:{cl['name']:>15}: {len(image_paths):>5} {len(cl['files_train']):>5} {len(cl['files_val']):>5} {len(cl['files_test']):>5}")
        else:
            folds_train = []
            folds_val = []
            for i in range(self.folds):
                fold_size = (train_size + val_size) // self.folds
                start = i * fold_size
                end = start + fold_size if i < self.folds - 1 else (train_size + val_size)
                folds_val.append(image_paths[start:end])
                folds_train.append(image_paths[:start] + image_paths[end:train_size])
                print(f" Fold {i+1}/{self.folds} - Number of images in {cl['label']:>2}:{cl['name']:>15}: {len(image_paths):>5} {len(folds_train[-1]):>5} {len(folds_val[-1]):>5} {len(cl['files_test']):>5}")

            cl['folds_train'] = folds_train
            cl['folds_val'] = folds_val
        return cl


    def _get_data(self, 
                class_name: str = None,
                oneVsAll: bool = False,
                LABEL_CLASS: int=None,
                LABEL_OTHER: int=None,
                convert_to_gray: bool = True,
                fold: int = None) -> list[np.ndarray]:
        images_train, labels_train, paths_train, images_val, labels_val, paths_val, images_test, labels_test, paths_test = [], [], [], [], [], [], [], [], []
        
        print("                                    Class  Tot #    Train       Val      Test")

        tot_files = 0
        for cls in self.classes:
            if oneVsAll:
                label = LABEL_CLASS if cls["name"] == class_name else LABEL_OTHER
                augm_goal = min(500, max(100, len(cls['files_train'])*4)) if cls["name"] == class_name else min(1000, max(100, len(cls['files_train'])*4))
            else:
                label = cls['label']
                augm_goal = self.augmentation_goal

            files_train = cls['files_train'] if self.folds is None else cls['folds_train'][fold]
            images_t, labels_t, paths_t = self.load_images(files_train, label, augmentation_goal=augm_goal, convert_to_gray=convert_to_gray)
            images_train.extend(images_t)
            labels_train.extend(labels_t)
            paths_train.extend(paths_t)

            files_val = cls['files_val'] if self.folds is None else cls['folds_val'][fold]   
            images_v, labels_v, paths_v = self.load_images(files_val, label, convert_to_gray=convert_to_gray)
            images_val.extend(images_v)
            labels_val.extend(labels_v)
            paths_val.extend(paths_v)

            images_s, labels_s, paths_s = self.load_images(cls['files_test'], label, convert_to_gray=convert_to_gray)
            images_test.extend(images_s)
            labels_test.extend(labels_s)
            paths_test.extend(paths_s)

            print(f"Number of images in {cls['label']:>2}-{label:>2}:{cls['name']:>15}: {cls['n_files']:>4}: "+
                  f"{len(files_train):>3}->{len(images_t):>3}, "+
                  f"{len(files_val):>3}->{len(images_v):>3}, "+
                  f"{len(cls['files_test']):>3}->{len(images_s):>3}")
            tot_files += cls['n_files']

        print(f"Total number of files: {tot_files}")

        indices = np.arange(len(images_train))
        np.random.shuffle(indices)

        indices_val = np.arange(len(images_val))
        np.random.shuffle(indices_val)

        return [np.asarray(images_train)[indices], np.asarray(labels_train)[indices], np.asarray(paths_train)[indices], 
                np.asarray(images_val)[indices_val], np.asarray(labels_val)[indices_val], np.asarray(paths_val)[indices_val], 
                np.asarray(images_test), np.asarray(labels_test), np.asarray(paths_test)]


    def load_images(self, file_paths, label, augmentation_goal=None, convert_to_gray=False):
        images = []
        labels = []
        paths = []

        augmentation_factor = int((augmentation_goal - len(file_paths)) / len(file_paths)) if augmentation_goal is not None else 0
        #print(f"Augmentation factor: {augmentation_factor} for label {label} with {len(file_paths)} images.")
        #print(f"Augmentation goal: {augmentation_goal} for label {label} with {len(file_paths)} images.")

        for i, file_path in enumerate(file_paths):
            
            img = cv2.imread(os.path.join(file_path))        

            #augmentation
            aug_images, aug_paths = [img], [str(file_path)]
        
            for j in range(augmentation_factor):
                aug_image_path = os.path.join(file_path)+f"-{j}-aug.png"
                if os.path.exists(str(aug_image_path)):
                    aug_image = cv2.imread(aug_image_path)
                else:
                    #print(f"Creating augmented image: {aug_image_path}")
                    aug_image = imgaug.create_new_image(img)
                    cv2.imwrite(aug_image_path, aug_image)
                aug_images.append(aug_image)
                aug_paths.append(aug_image_path)

            # resize, normalize
            for j in range(len(aug_images)):
                if(convert_to_gray):
                    aug_images[j] = cv2.cvtColor(aug_images[j], cv2.COLOR_BGR2GRAY) 
                aug_images[j] = cv2.resize(aug_images[j], self.image_size)            
                aug_images[j] = aug_images[j] / 256.0

            images.extend(aug_images)
            paths.extend(aug_paths)

        labels.extend([label] * len(images))

        return images, labels, paths    