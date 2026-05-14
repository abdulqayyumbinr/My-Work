# Learning Log  
## Transfer Learning with MobileNetV2 for Playing Card Classification

---

# Project Overview

For this project, I built an AI image classification system capable of recognising **53 different playing card classes**.

The project was split into two main stages:

- **Part A:** Build a standard CNN model from scratch
- **Part B:** Research and apply an advanced Computer Vision technique that was not taught in class

After completing the baseline CNN in Part A, I researched a more advanced technique called **Transfer Learning** using the **MobileNetV2** architecture.

This Learning Log explains:

1. What Transfer Learning is  
2. How I implemented it in my project  
3. How MobileNetV2 works internally  
4. Why it improved my model performance  
5. What I learned from the experience  

---

# 1. The Concept

## What New Technique Did I Research?

The new technique I researched was:

# **Transfer Learning using MobileNetV2**

Transfer Learning is a Computer Vision technique where a model that was already trained on a massive dataset is reused for a new task.

Instead of training an entire neural network from zero, we can reuse the visual knowledge that the model already learned.

---

## Why I Chose This Technique

I chose Transfer Learning because:

- My dataset was relatively small compared to industrial datasets
- Training large CNNs from scratch takes a long time
- Pretrained models are known to achieve higher accuracy
- I wanted to explore how real-world AI systems are built

I specifically chose **MobileNetV2** because it is:

- Lightweight
- Fast
- Efficient
- Designed for image classification
- Commonly used in real-world applications

Compared to heavier models like VGG or ResNet, MobileNetV2 gives strong performance while using fewer computations.

---

# 2. Understanding Transfer Learning

## The Main Idea

MobileNetV2 was originally trained on a huge dataset called **ImageNet**.

ImageNet contains:

- Over 1 million images
- 1000 object categories

During training, the model learned important visual features such as:

- Edges
- Shapes
- Textures
- Patterns
- Object structures

These features are useful for many image recognition tasks — including playing card classification.

Instead of forcing my model to relearn these basic features from scratch, I reused the pretrained knowledge.

This dramatically improved efficiency and performance.

---

# 3. How MobileNetV2 Works Internally

One of the most interesting parts of this project was learning how MobileNetV2 actually works "under the hood".

---

# A) Feature Extraction

The early layers of a CNN usually learn very basic visual information.

Examples include:

- Horizontal edges
- Vertical edges
- Curves
- Corners
- Texture patterns

As the network becomes deeper, it starts learning more complex information.

For example:

- Card shapes
- Suit symbols
- Numbers and letters
- Overall card structure

Because MobileNetV2 already learned these features from ImageNet, it could recognise useful patterns much faster than my baseline CNN.

---

# B) Depthwise Separable Convolutions

One major improvement used inside MobileNetV2 is something called:

# **Depthwise Separable Convolution**

A normal convolution layer performs a large amount of computation.

MobileNetV2 makes this process more efficient by splitting the operation into two smaller steps.

---

## Step 1 — Depthwise Convolution

A separate filter is applied to each input channel individually.

This allows the network to detect features independently for each channel.

---

## Step 2 — Pointwise Convolution

A small 1×1 convolution is then used to combine all the extracted information together.

---

## Why This Is Important

This method:

- Reduces computation
- Uses less memory
- Speeds up training
- Makes the network lightweight
- Maintains strong accuracy

This is one reason why MobileNetV2 is commonly used on mobile devices and lower-powered hardware.

---

# C) Inverted Residual Blocks

MobileNetV2 also uses a structure called:

# **Inverted Residual Blocks**

Traditional CNNs usually compress information early.

MobileNetV2 does the opposite:

1. Expands the feature channels
2. Processes the information
3. Compresses the channels again

This helps preserve important visual information while still keeping the model efficient.

---

# D) Linear Bottlenecks

Another interesting concept I learned was:

# **Linear Bottlenecks**

Most CNNs apply activation functions like ReLU after every layer.

However, MobileNetV2 removes some activations in low-dimensional layers.

This reduces information loss and helps the model preserve more useful features.

---

# 4. Implementation

Below is the actual code I used in my project.

---

## Step 1 — Load the Pretrained MobileNetV2 Model

```python
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(128,128,3)
)
```

### What This Does

- Loads MobileNetV2 with pretrained ImageNet weights
- Removes the original classification head
- Keeps only the feature extraction layers

This allows the model to adapt to my custom playing card dataset.

---

## Step 2 — Freeze the Base Model

```python
for layer in base_model.layers:
    layer.trainable = False
```

### Why This Matters

Freezing the layers prevents the pretrained weights from changing during training.

This means:

- The model keeps its learned visual knowledge
- Training becomes faster
- Overfitting is reduced

---

## Step 3 — Add Custom Classification Layers

```python
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)

predictions = Dense(53, activation='softmax')(x)
```

### What I Added

I added:

- Global Average Pooling
- Dense layer
- Dropout layer
- Final Softmax output layer

The final layer uses:

```python
Dense(53, activation='softmax')
```

because the project required classification across **53 playing card classes**.

---

# 5. Additional Technique — Data Augmentation

I also implemented Data Augmentation to improve generalisation.

```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
```

---

## How Data Augmentation Works

Data augmentation artificially creates new image variations during training.

Examples include:

- Rotating cards
- Zooming images
- Flipping images
- Slight distortions

This increases dataset diversity without needing additional real images.

---

## Why It Improved Performance

Without augmentation, the model may memorise the training images.

Data augmentation forces the model to learn more general patterns instead of memorising exact positions or orientations.

This helped:

- Reduce overfitting
- Improve validation accuracy
- Make predictions more stable

---

# 6. Impact on Model Performance

After implementing Transfer Learning and Data Augmentation, I observed several improvements compared to my baseline CNN.

---

# A) Faster Training

The pretrained model already understood basic image features.

This meant the network did not need to learn everything from scratch.

Training became much faster.

---

# B) Better Accuracy

MobileNetV2 extracted stronger and more detailed visual features compared to my standard CNN.

This improved:

- Validation accuracy
- Test accuracy
- Overall classification quality

---

# C) Reduced Overfitting

My baseline CNN had a higher risk of memorising the training data.

Transfer Learning reduced this problem because:

- Pretrained features are more generalised
- Dropout regularisation reduced dependency on individual neurons
- Data augmentation increased image variety

---

# D) More Stable Learning Curves

The training and validation graphs became smoother and more consistent.

Validation performance improved more steadily compared to the baseline CNN.

---

# 7. What I Learned

This project taught me several important lessons about modern Computer Vision systems.

---

## Key Technical Learnings

I learned that:

- Transfer Learning is extremely powerful
- Pretrained models save large amounts of training time
- Efficient architectures can outperform larger custom models
- Data augmentation improves model robustness
- Understanding how CNNs work internally is important for improving performance

---

## Industry Understanding

Before this project, I mainly understood simple CNN pipelines.

After researching MobileNetV2, I now better understand:

- Real-world AI workflows
- How pretrained models are reused in industry
- Why efficiency matters in production systems
- How modern Computer Vision models are optimised

---

# 8. Final Reflection

This project helped me move beyond basic CNNs and explore techniques used in real production-level AI systems.

The most valuable part of the experience was not only improving accuracy, but also understanding *why* the improvements happened.

I learned that successful AI systems are not simply built by creating larger networks.

Instead, performance often comes from:

- Reusing pretrained knowledge
- Designing efficient architectures
- Applying strong preprocessing techniques
- Preventing overfitting
- Understanding how the model learns internally

Overall, Transfer Learning with MobileNetV2 significantly improved my understanding of Computer Vision and deep learning model optimisation.
