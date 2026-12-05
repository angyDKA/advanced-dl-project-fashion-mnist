# Fashion-MNIST dataset

## Origin
Fashion-MNIST was created by Zalando Research in 2017.
The images come from Zalando, an online fashion shop: they are product photos of clothes, shoes and bags.
It was designed as a direct replacement for MNIST, a famous dataset of handwritten digits.

## Content
Fashion-MNIST contains 70,000 images in total.
They are split into a training set of 60,000 images and a test set of 10,000 images.
The dataset is balanced: each class has 7,000 images (6,000 for training and 1,000 for testing).

## Image format
Each image is 28 x 28 pixels, in grayscale (one channel, no color).
Each pixel is a value between 0 (black) and 255 (white).
Each image shows a single centered item on a plain background.

## The 10 classes
Each image has a label between 0 and 9:
- 0: T-shirt/top
- 1: Trouser
- 2: Pullover
- 3: Dress
- 4: Coat
- 5: Sandal
- 6: Shirt
- 7: Sneaker
- 8: Bag
- 9: Ankle boot

## Why this dataset
According to its authors, MNIST has three problems:
- it is too easy: modern models reach over 99% accuracy, so it no longer shows the difference between good and bad models;
- it is overused by the research community;
- it does not represent modern computer vision tasks.
Fashion-MNIST is harder, but keeps the same format (same size, same number of images and classes), so it can be used with the same code.

## Limitations
The images are small and in grayscale, so details such as color, texture or fabric are lost.
Each image shows one item on a plain background, which is far from real-world photos.
Some classes look very similar (for example Shirt, T-shirt/top, Pullover and Coat), which causes classification errors.

## Source
https://github.com/zalandoresearch/fashion-mnist
