# Music Genre Classification

**Ritesh Kumar Behera**  
University of Southampton  
Student ID: 37614002  
Email: rkb1u25@soton.ac.uk

## Abstract

For a long time, experts have sought to understand the nature of sound—what distinguishes one song from another, how sound can be visualized, and what makes one tone different from the next. This project aims to learn how to classify music into different genres using Deep Neural Network techniques on the GTZAN dataset. The findings of this project suggest that the convolutional representation remain highly effective for spectrogram-based genre classification with proper architecture and parameter tuning.

## 1. Introduction

The task at hand is to construct different Neural Network models to train on the given labelled GTZAN Dataset. This project evaluates and compares the ability of Deep Neural network methods to correctly classify the samples into their genres.

## 2. Experimental Setup

The GTZAN dataset contains audio samples from different songs which have labels of their respective genres like 'jazz', 'rock', 'pop' and others. There is also a folder of image dataset which consists of visual representations constructed using MEL spectrograms. This project uses both these datasets for classification purposes.

### 2.1. Dataset Preparation and Preprocessing

#### Image Dataset
The only preprocessing step needed for the image dataset is resizing each image to 180×180 pixels. No additional complex preprocessing steps are required, as the images were already clean and structurally consistent.

#### Audio Dataset
During initialisation, the wrapper Dataset class iterates over the audio files and excludes any corrupt audio files. Each audio clips undergo a standardised pipeline:

- All clips are resampled to 22,050 Hz
- Mixed down to mono by averaging across channels
- Clips exceeding 10 seconds are truncated
- Shorter clips are zero-padded on the right to ensure uniform length
- A composed non-spectrogram feature transformation is applied, consisting of an MFCC transform, computed over a mel filterbank of 128 bands (FFT window=2048, hop length=512)

### 2.2. Training Configuration and Procedure

After randomly splitting the preprocessed data into training, validation, and test subsets in a 70:20:10 ratio, respectively, each subset is wrapped in a DataLoader, with shuffling enabled only for the training loader to introduce stochasticity during training.

During each epoch, the model is set to training mode and iterates over batches. For each batch:

1. A forward pass computes the outputs
2. The loss is calculated
3. Backpropagation is performed via `optimiser.zero_grad()`, `loss.backward()`, and `optimiser.step()`
4. A smoothed epoch loss is tracked using an exponential moving average

For the image classifier, training is conducted for 50 and 100 epochs, while the audio model is trained until convergence using an Early Stopping criterion (patience=10, tolerance=0.0001) based on validation accuracy.

### 2.3. Evaluation

After each epoch, an evaluation function computes the average loss and accuracy over both the training and validation subsets, without gradient computation. Following the completion of the training loop, each model is evaluated on the test subset to record performance metrics, including accuracy, precision, and F1-score in a history object for each model, along with confusion matrices.

## 3. Proposed Model Architectures

The six models used for the classification task range from a simple fully connected baseline to convolutional and recurrent neural networks, progressively incorporating fine-tuning techniques such as batch normalisation, different optimisers, and GAN-based data augmentation to improve performance. To enable comparison between the models, the learning parameters are kept uniform:

- Learning rate: 1e-3
- Loss function: CrossEntropyLoss
- Optimiser: Adam (except Net4)

Net4 uses the RMSprop optimiser for comparison purposes.

### 3.1. Net1: Fully Connected Baseline

Net1 is a simple, fully connected feedforward network that serves as a baseline classifier. The input is first flattened into 1D vector, then passed through two hidden layers (1024→256), each followed by a ReLU activation, before a final output layer.

### 3.2. Net2: Convolutional Neural Network

Net2 is a CNN model composed of four convolutional blocks:

- Channel progression: 32→64→128→256
- Kernel size: 3
- Padding: 1
- Activation: ReLU
- Arranged in two pairs, each followed by max-pooling layer (2×2)
- AdaptiveAvgPool2d layer used between convolution and classifier block to reduce spatial dimensions

### 3.3. Net3: CNN with Batch Normalisation and Adam Optimiser

Net3 extends Net2 by introducing Batch Normalisation after every convolutional layer. Similarly, the classifier also adds a BatchNorm1d layer. This stabilises activations and accelerates convergence during training. Net1, Net2 and Net3 all are trained using the Adam optimiser.

### 3.4. Net4: CNN with Batch Normalisation and RMSprop Optimiser

Net4 shares the exact same architecture as Net3. The key distinction is the use of the RMSprop optimiser with the following parameters:

- Learning rate (alpha): 0.99
- Epsilon: 0.99
- Weight decay: 1e-4 (for L2 regularisation)

This allows comparison between optimiser behaviours on an identical architecture.

### 3.5. Net5: LSTM-based Recurrent Network

Net5 follows a recurrent neural network architecture for input MFCC tensors from the audio dataset. The architecture consists of:

1. Input tensors transposed to shape (batch, time, N_MFCC)
2. Passed through a 3-layer bidirectional LSTM with hidden size 256, yielding 512-dimensional output per time step
3. Outputs normalised via Layer normalisation
4. Aggregated to the final concatenated forward and backward hidden states by combining mean pooling across all timesteps
5. This combined 512-d tensor passed through a 3-layer fully connected classifier (512→256→128) with ReLU activation and dropout layers to produce output logits

### 3.6. Net6: LSTM with GAN-based Data Augmentation

Net6 extends the LSTM-based architecture of Net5 but incorporates GAN-based data augmentation to improve generalisation. A GAN model, consisting of a Generator and a Discriminator, is trained for 50 epochs in an adversarial setting to enable the generator model to synthesise fake audio inputs from the real ones.

#### Generator Architecture
- Input: 100 dimension vector
- Four transposed convolutional layers with ReLU activations
- Final layer: Tanh activation
- Output is padded to match the shape of original dataset tensors

#### Discriminator Architecture
- Receives MFCC tensor
- 4 strided convolutional layers with LeakyReLU activations
- Adaptive Average Pooling layer
- Fully Connected Layer with Sigmoid activation to produce probability score

After the generator is trained to produce synthetic samples equal in size to the training set, the generated samples are combined with the original dataset, forming augmented training data. Net6 is then trained with this enriched dataset, aiming to reduce overfitting and improve generalisation.

## 4. Results and Discussions

### Results Table

| Model | Accuracy | Precision | F1 Score |
|-------|----------|-----------|----------|
| Net1 (50 epochs) | 52.12% | 53.14% | 49.72% |
| Net1 (100 epochs) | 50.04% | 50.31% | 46.02% |
| Net2 (50 epochs) | 67.03% | 69.43% | 66.75% |
| Net2 (100 epochs) | 61.57% | 64.31% | 62.21% |
| Net3 (50 epochs) | 76.02% | 82.28% | 77.01% |
| Net3 (100 epochs) | 68.63% | 76.11% | 68.71% |
| Net4 (50 epochs) | 78.20% | 80.12% | 78.29% |
| Net4 (100 epochs) | 78.13% | 80.69% | 78.75% |
| Net5 | 68.43% | 67.95% | 66.71% |
| Net6 | 67.31% | 68.96% | 66.53% |

### 4.1. Image Classifier Models (Net1-Net4)

As observed from the results table, the performance of the classifier models improves gradually with the upgrade of architecture or parameters. Starting from the baseline model Net1, introducing blocks of convolutional layers before the classifier improves performance significantly (~15%). This improvement can be attributed to the spatial inductive bias of the convolutional layers, which learn local patterns and translation invariance that dense layers cannot.

With the introduction of the batch normalisation layer in Net3, and making the model more complex, the accuracy score also improves significantly (~10%). Replacing Adam with RMSprop optimiser in Net4 yields an additional but marginal improvement (~2%) in the accuracy score and achieves the highest F1-score (~78%).

#### Overfitting Analysis

Net1, Net2 and Net3 exhibit clear overfitting when training epochs are doubled from 50 to 100, resulting in slight drop in test accuracy, precision and F1 score. This drop is minute in case of Net4 suggesting better convergence.

#### Training Dynamics

- **Net1**: Relatively stable for both 50 and 100 epochs training, but shows increasing gap between validation and training curve in the subsequent epochs
- **Net2**: Generalizes better due to its convolutional structure, though the gap still persists to some extent
- **Net3 & Net4**: Highly unstable training and validation curves reaching 100% training accuracy within few epochs. The oscillations observed in Net3 are due to BatchNorm computing unstable running statistics in early epochs, causing fluctuations. In Net4, the interaction of RMSprop with BatchNorm further destabilises training, as RMSprop's adaptive learning rates amplify the fluctuations

Despite the training instability of Net3 and Net4, their performance on the test data are the best. **Net4 achieves the highest F1 score (~78%) making it the best performing model.**

### 4.2. Audio Classifier Models (Net5-Net6)

As observed from the results table, performance reduces as we move from a spectrogram image dataset to time-based MFCC features extracted from the audio dataset. Net5 achieves accuracy of 68.43%, precision of 67.95% and F1 score of 66.71%, comparable to the convolutional architecture in Net2, suggesting the LSTMs capture temporal structure of the audio signals with similar effectiveness to CNNs.

Performance reduces slightly further (~1%) as the training data is augmented with GAN-generated synthetic samples, suggesting data augmentation does not provide an effective benefit in this case.

#### Training Dynamics Analysis

- **Net5**: Large gap between the training and validation accuracy curves persists, suggesting similar moderate overfitting
- **Net6**: Validation accuracy exceeds training accuracy throughout the training process. This can be attributed to the introduction of a synthetic distribution shift, i.e. the model trains on a harder and more diverse dataset than it is validated on. This enables Net6 model to generalise better to real dataset

However, despite better training dynamics, the marginal drop in test F1 score (~0.5%) and accuracy (~1%) suggests the GAN-generated samples do not effectively replicate the real data distribution. Therefore, data augmentation in Net6 is not favourable for this task.

## 5. Conclusions

This project built and evaluated six deep neural networks for classification purposes across image and audio inputs. The results demonstrate that the convolutional layer architecture with increasing model complexity consistently outperforms fully-connected baselines using mel-spectrogram images as inputs.

Similar performance can be achieved through a bi-directional LSTM setup using time-based MFCC audio features as inputs. Batch Normalisation and RMSprop help the CNN architecture achieve the best performance despite the training instability. Although GAN-augmentation of the training dataset can help to generalise better, it is not effective when it comes to performance.

## 6. Reflection: Invariance and Equivariance in Deep Learning

As a deep learning enthusiast, it is essential for those working with deep learning technologies not just to treat neural networks as black boxes, i.e. just tweaking the hyperparameters and adding layers to achieve better accuracy results, but also to really understand in detail the hidden structural attributes that operate behind the scene to achieve those results.

One such hidden attribute that was discussed in the lab session was Invariance and Equivariance. The ability of a deep machine learning model to retain or transform the output in a predictable and matching manner, when the input undergoes a transformation forms the foundation of the Invariance and Equivariance properties. This characteristic helps models improve their ability to generalise, enabling them to handle and distinguish between new, unforeseen data more effectively. A good deep learning model architecture should aim to enforce a mathematical property through its complexity rather than encouraging it through data.

### Impact of Convolutional Neural Networks

The evolution of Convolutional Neural Networks has had a very profound impact on the deep learning industry by substantially strengthening the invariance and equivariance properties of neural networks. CNNs can achieve good translation equivariance as they use the same filter to slide across an image input, guaranteeing the model mostly cares that a feature exists, rather than giving importance to where it exists.

As discussed in the session, the shallow layers of CNN networks exhibit equivariance early in the training process, while deeper layers take more effort. This mirrors human perception of detecting precise movements faster than recognising abstract concepts.

### Domain-Specific Considerations

At the same time, some examples like in case of self-driving cars and medical CT scans, invariance is actually desirable. In such cases, flipping an input can fundamentally alter its semantic meaning, thus affecting the usability of the model itself.

### Techniques for Achieving Invariance and Equivariance

There are some unique techniques that researchers use to achieve good invariance and equivariance for a deep learning model:

- **Data Augmentation**: A brute-force trick that helps prevent overfitting in deep learning models. It acts as a flexible, practical way to enable models to learn encoded transformations (like rotation or scaling) on input datapoints.

- **For Audio Datasets**: Achieving good invariance and equivariance on a model that takes audio feature inputs presents a complex problem. As observed from the experiment conducted in this project, applying certain transformations does not necessarily change the output as audio datasets exhibit analogous properties. Techniques such as GAN-based dataset augmentation, when used with a complex architecture, can improve dataset quality and enhance model generalisability.

### Recommendations for Future Work

For improvement in the invariance and equivariance properties of a deep learning model in any future experiments, I would suggest the use of a further complex architectural structure, such as an Attention layer in the model. This architecture allows the model to add significance to certain input features that actually hold more importance while predicting outputs.

In conclusion, a thorough understanding of invariance and equivariance is essential for moving beyond naive deep learning practices and towards the construction of reliable, robust, and deployment-ready AI systems.

## References

[1] "Comp6252 - music genre classification · gitlab." [Online]. Available: https://git.soton.ac.uk/rkb1u25/comp6252-music-genre-classification

[2] B. Saritha, G. Purnachandrarao, K. Nandini, D. Vaishanvi, K. Meghana, and A. K. Monsley, "GAN-based speaker identification and age estimation using a deep learning approach," in 2025 Global Conference on Information Technology and Communication Networks, GITCON 2025. Institute of Electrical and Electronics Engineers Inc., 2025.

[3] B. Zhi, F. Yang, N. Seneviratne, and P. Owen, "Synthesizing audio using generative adversarial networks."
