# Fashion-MNIST images and classifier results

## Image properties
In our project, the Fashion-MNIST images were loaded with torchvision.
Each image is a 28 x 28 single-channel grayscale image, stored as uint8 with pixel values from 0 to 255.
The background is black (pixel value 0) and the item is brighter.
Each image shows one centered item.

## Data split used in the project
Our project uses the official Fashion-MNIST split: 60,000 training images and 10,000 test images.
A stratified validation set of 10,000 images was taken from the training images (random_state=42).
The final split is 50,000 train, 10,000 validation and 10,000 test images.
The test set is never used for tuning. The baseline and the CNN are evaluated on the same test set.

## Class balance
The 10 Fashion-MNIST classes are perfectly balanced in our split: 5,000 train, 1,000 validation and 1,000 test images per class.
Because the classes are balanced, accuracy and macro-averaged F1-score are very close.

## Data quality
The exploratory data analysis (EDA) of Fashion-MNIST found no missing (NaN) values and no all-black (blank) images.
It found no exact duplicate images within the training set, none within the test set, and no overlap between the training and test sets.

## Shapes and visual overlap
In the EDA, the mean image of each class shows its average silhouette.
Trouser, Sandal, Sneaker, Bag and Ankle boot have distinct silhouettes.
The upper-body garments T-shirt/top, Pullover, Coat and Shirt have very similar mean silhouettes, which is the main source of classification errors.

## Preprocessing
Before training the classifiers, pixel values are normalized to the range [0, 1] by dividing by 255.
Because the images are grayscale, color features are useless; shape features such as HOG (Histogram of Oriented Gradients) work better for the baseline.

## Baseline classifier results
The traditional machine learning baseline compared three models on the validation set:
- Raw pixels + Logistic Regression: 86.3% accuracy
- HOG + LinearSVC: 88.8% accuracy
- HOG + Random Forest: 87.5% accuracy
The best baseline, HOG + LinearSVC (C=0.01), reaches 88.6% accuracy and a macro F1-score of 0.885 on the test set.

## CNN classifier results
The deep learning classifier is a CNN trained with PyTorch.
Two configurations were compared on the validation set: Config A (learning rate 1e-3, dropout 0.3) reached 94.3% accuracy, Config B (learning rate 5e-4, dropout 0.4) reached 93.8%.
The chosen CNN (Config A) reaches 93.5% accuracy and a macro F1-score of 0.935 on the test set.
The CNN is about 5 points more accurate than the HOG + LinearSVC baseline (93.5% vs 88.6%).

## Easiest and hardest classes
For both classifiers, Shirt is the hardest class: its test F1-score is 0.69 with the baseline and 0.81 with the CNN.
Coat, Pullover and T-shirt/top are also harder than average (CNN F1-scores between 0.89 and 0.91).
Bag, Trouser and Sandal are the easiest classes: the CNN reaches an F1-score of about 0.98 to 0.99 on them.

## Per-class F1-scores
Test F1-scores per class (baseline HOG + LinearSVC / CNN):
- T-shirt/top: 0.84 / 0.89
- Trouser: 0.97 / 0.99
- Pullover: 0.82 / 0.91
- Dress: 0.88 / 0.93
- Coat: 0.81 / 0.90
- Sandal: 0.96 / 0.98
- Shirt: 0.69 / 0.81
- Sneaker: 0.94 / 0.97
- Bag: 0.97 / 0.99
- Ankle boot: 0.96 / 0.97

## Limitations of the images
The low resolution (28 x 28) and the lack of color hide fine details such as texture.
This also limits the realism of images produced by generative models trained on Fashion-MNIST.
