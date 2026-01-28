from albumentations import (
    Compose, Rotate, Affine, RandomBrightnessContrast, GaussNoise,
    MotionBlur, MedianBlur, GridDistortion, ElasticTransform, ImageCompression,
    CoarseDropout, ToGray, CLAHE, Sharpen, Blur, RandomGamma, RandomShadow,
    OpticalDistortion, Perspective, OneOf
)
import cv2

# Augmentation pipeline optimized for scanned documents. Simulates common scanning artifacts and variations.

def strong_aug(p=0.5):

    return Compose([
        # 1. Geometric transformations (scanning angle, alignment issues)
        Rotate(
            limit=(-3, 3),
            p=0.6,
            border_mode=cv2.BORDER_CONSTANT,
            fill=255  # White border
        ),

        # 2. Perspective distortion (common in phone scans and non-flat documents)
        Perspective(
            scale=(0.02, 0.04),
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT,
            fill=255  # White border
        ),

        # 3. Minor shifts, scaling, and rotation (document placement variations)
        Affine(
            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            scale=(0.9, 1.1),
            rotate=(-1, 1),
            p=0.4,
            border_mode=cv2.BORDER_CONSTANT,
            fill=255  # White border
        ),
        # 4. Scanning noise and blur artifacts
        OneOf([
            GaussNoise(p=1.0),                          # Scanner sensor noise
            MotionBlur(blur_limit=(3, 5), p=1.0),       # Movement during scan
            MedianBlur(blur_limit=3, p=1.0),            # Slight blur
            Blur(blur_limit=(3, 3), p=1.0),             # General blur
        ], p=0.5),

        # 5. Document warping (paper curl, book spine distortion)
        OneOf([
            GridDistortion(
                num_steps=5,
                distort_limit=0.10,
                p=1.0,
                border_mode=cv2.BORDER_CONSTANT,
                fill=255  # White border
            ),
            ElasticTransform(
                alpha=1, 
                sigma=20, 
                p=1.0,
                border_mode=cv2.BORDER_CONSTANT,
                fill=255  # White border
            ),
            OpticalDistortion(
                distort_limit=0.2,
                p=1.0,
                border_mode=cv2.BORDER_CONSTANT,
                fill=255  # White border
            ),
        ], p=0.35),

        # 6. Lighting and contrast variations (scanner lighting inconsistencies)
        RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.5
        ),

        # 7. Gamma correction (exposure variations)
        RandomGamma(gamma_limit=(85, 115), p=0.3),

        # 8. Shadow effects (from document curl or scanning lid)
        RandomShadow(
            shadow_roi=(0, 0.5, 1, 1),
            num_shadows_limit=(1, 2),
            shadow_dimension=5,
            p=0.15
        ),

        # 9. Adaptive histogram equalization or sharpening
        OneOf([
            CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
            Sharpen(alpha=(0.1, 0.3), lightness=(0.8, 1.2), p=1.0),
        ], p=0.2),

        # 10. Compression artifacts (JPEG compression from scanning/saving)
        ImageCompression(
            quality_range=(50, 95),
            p=0.4
        ),

        #11. Small occlusions (dirt, smudges, artifacts on scanner)
        CoarseDropout(
            num_holes_range=(1, 5),
            hole_height_range=(5, 15),
            hole_width_range=(5, 15),
            fill=0,  # Black spots
            p=0.2
        ),

        #12. Optional: Convert to grayscale (many scanned docs are grayscale)
        # ToGray(p=0.1),]
    ], p=p)


def create_new_image(image):
    augmentation = strong_aug(p=0.5)
    augmented = augmentation(image=image)
    return augmented['image']
