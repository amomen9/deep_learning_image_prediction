Fashion-MNIST:



**Model MLP:**



**1) SGD (10 epochs, lr = 0.1)**



**relu:**

training accuracy: 89.40%

validation accuracy: 87.70%

best validation accuracy: 88.55% at epoch 9, loss: 0.3175



**leaky relu:**

training accuracy: 89.35%

validation accuracy: 87.83%

best validation accuracy: 88.57% at epoch 9, loss: 0.3194



**gelu:**

training accuracy: 87.85%

validation accuracy: 87.08%

best validation accuracy: 87.72% at epoch 9, loss: 0.3487





**2) SGD with momentum=0.9 (10 epochs, lr = 0.1)**



**relu:**

training accuracy: 89.26%

validation accuracy: 87.77%

best validation accuracy: 88.38% at epoch 8, loss: 0.3332



**leaky relu:**

training accuracy: 89.36%

validation accuracy: 88.50%

best validation accuracy: 88.50% at epoch 10, loss: 0.3401



**gelu:**

training accuracy: 90.52%

validation accuracy: 89.12%

best validation accuracy: 89.12% at epoch 10, loss: 0.3104





**3) Adam (10 epochs, lr = 0.001)**



**relu:**

training accuracy: 91.63%

validation accuracy: 90.00%

best validation accuracy: 90.00% at epoch 10, loss: 0.2957



**leaky relu:**

training accuracy: 91.57%

validation accuracy: 89.93%

best validation accuracy: 89.98% at epoch 9, loss: 0.3027



**gelu:**

training accuracy: 92.64%

validation accuracy: 90.52%

best validation accuracy: 90.52% at epoch 10, loss: 0.2898





**4) Adam with xavier init (10 epochs, lr = 0.001)**



**relu:**

training accuracy: 91.66%

validation accuracy: 89.25%

best validation accuracy: 89.78% at epoch 8, loss: 0.2955



**leaky relu:**

training accuracy: 91.83%

validation accuracy: 89.40%

best validation accuracy: 90.08% at epoch 9, loss: 0.2907



**gelu:**

training accuracy: 93.06%

validation accuracy: 89.32%

best validation accuracy: 89.67% at epoch 8, loss: 0.3027





**5) Adam with kaiming init (10 epochs, lr = 0.001)**



**relu:**

training accuracy: 91.97%

validation accuracy: 89.40%

best validation accuracy: 89.62% at epoch 8, loss: 0.3011



**leaky relu:**

training accuracy: 91.76%

validation accuracy: 88.85%

best validation accuracy: 89.53% at epoch 9, loss: 0.3167



**gelu:**

training accuracy: 93.10%

validation accuracy: 89.38%

best validation accuracy: 90.15% at epoch 9, loss: 0.2986





**6) Adam with weight decay = 0.0001 (L2) (10 epochs, lr = 0.001)**



**relu:**

training accuracy: 90.89%

validation accuracy: 89.58%

best validation accuracy: 89.58% at epoch 10, loss: 0.2919



**leaky relu:**

training accuracy: 90.80%

validation accuracy: 89.47%

best validation accuracy: 89.47% at epoch 10, loss: 0.2975



**gelu:**

training accuracy: 91.27%

validation accuracy: 89.93%

best validation accuracy: 89.93% at epoch 10, loss: 0.2877





**7) AdamW with weight decay = 0.0001 (10 epochs, lr = 0.001)**



**relu:**

training accuracy: 91.54%

validation accuracy: 89.92%

best validation accuracy: 89.92% at epoch 10, loss: 0.2939



**leaky relu:**

training accuracy: 91.66%

validation accuracy: 89.98%

best validation accuracy: 89.98% at epoch 10, loss: 0.2962



**gelu:**

training accuracy: 92.68%

validation accuracy: 90.53%

best validation accuracy: 90.53% at epoch 10, loss: 0.2924





**8) Adam with dropout (10 epochs, lr = 0.001)**



**gelu:**



**p=0.1**

training accuracy: 91.89%

validation accuracy: 89.52%

best validation accuracy: 89.85% at epoch 7, loss: 0.2882



**p=0.2**

training accuracy: 91.08%

validation accuracy: 89.85%

best validation accuracy: 89.85% at epoch 10, loss: 0.2943



**p=0.5**

training accuracy: 88.19%

validation accuracy: 89.35%

best validation accuracy: 89.35% at epoch 10, loss: 0.2969





**3 BEST MLP configs:**



**1. GELU + Adam (lr = 0.001) --> 90.52%**

**test accuracy --> 89.16% (20 epochs --> 89.51%)**



**2. GELU + AdamW (lr = 0.001, weight decay = 0.0001) --> 90.53%**

**test accuracy --> 89.08%**



**3. GELU + Adam (lr = 0.001) + dropout p = 0.2 --> 89.85%**

**test accuracy -->** 









**Model CNN:**



**1) SGD (10 epochs, lr = 0.1)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 90.97%

validation accuracy: 89.97%

best validation accuracy: 89.98% at epoch 8, loss: 0.2896



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 90.95%

validation accuracy: 89.95%

best validation accuracy: 90.00% at epoch 8, loss: 0.2902



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 90.61%

validation accuracy: 89.82%

best validation accuracy: 89.82% at epoch 10, loss: 0.2838







**2) SGD with momentum=0.9 (10 epochs, lr = 0.1)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 89.46%

validation accuracy: 88.52%

best validation accuracy: 89.00% at epoch 8, loss: 0.3190



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 89.90%

validation accuracy: 88.10%

best validation accuracy: 89.38% at epoch 7, loss: 0.3061



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 92.54%

validation accuracy: 91.02%

best validation accuracy: 91.02% at epoch 10, loss: 0.2473





**3) Adam (10 epochs, lr = 0.001)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.47%

validation accuracy: 90.37%

best validation accuracy: 90.37% at epoch 10, loss: 0.2672



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.61%

validation accuracy: 90.03%

best validation accuracy: 90.28% at epoch 7, loss: 0.2739



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.48%

validation accuracy: 90.53%

best validation accuracy: 90.70% at epoch 8, loss: 0.2720





**4) Adam with xavier init (10 epochs, lr = 0.001)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.90%

validation accuracy: 90.98%

best validation accuracy: 91.17% at epoch 9, loss: 0.2598



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.93%

validation accuracy: 90.83%

best validation accuracy: 90.95% at epoch 9, loss: 0.2601



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.21%

validation accuracy: 90.90%

best validation accuracy: 90.90% at epoch 10, loss: 0.2616





**5) Adam with kaiming init (10 epochs, lr = 0.001)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 92.94%

validation accuracy: 91.37%

best validation accuracy: 91.37% at epoch 10, loss: 0.2484



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 92.91%

validation accuracy: 91.22%

best validation accuracy: 91.23% at epoch 9, loss: 0.2466



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 92.73%

validation accuracy: 91.32%

best validation accuracy: 91.32% at epoch 10, loss: 0.2447





**6) Adam with weight decay = 0.0001 (L2) (10 epochs, lr = 0.001)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.31%

validation accuracy: 90.20%

best validation accuracy: 90.20 at epoch 10, loss: 0.2707



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.44%

validation accuracy: 89.97%

best validation accuracy: 90.05% at epoch 8, loss: 0.2774



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.35%

validation accuracy: 90.42%

best validation accuracy: 90.62% at epoch 8, loss: 0.2745





**7) AdamW with weight decay = 0.0001 (10 epochs, lr = 0.001)**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.44%

validation accuracy: 90.42%

best validation accuracy: 90.42% at epoch 10, loss: 0.2679



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.59%

validation accuracy: 89.93%

best validation accuracy: 90.25% at epoch 7, loss: 0.2738



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.51%

validation accuracy: 90.53%

best validation accuracy: 90.65% at epoch 8, loss: 0.2722





**8) Adam with dropout (10 epochs, lr = 0.001)**



**p=0.1:**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.06%

validation accuracy: 90.37%

best validation accuracy: 90.37% at epoch 10, loss: 0.2671



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.27%

validation accuracy: 90.55%

best validation accuracy: 90.65% at epoch 9, loss: 0.2625



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 91.16%

validation accuracy: 90.73%

best validation accuracy: 90.73% at epoch 10, loss: 0.2632



**p=0.2:**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 90.55%

validation accuracy: 90.48%

best validation accuracy: 90.48% at epoch 10, loss: 0.2629



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 90.74%

validation accuracy: 90.75%

best validation accuracy: 90.75% at epoch 10, loss: 0.2606



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 90.76%

validation accuracy: 90.63%

best validation accuracy: 90.63% at epoch 10, loss: 0.2622



**p=0.5:**



**relu:**



k=3, p=1 (channels 16,32):



training accuracy: 89.02%

validation accuracy: 90.20%

best validation accuracy: 90.28% at epoch 9, loss: 0.2766



**leaky relu:**



k=3, p=1 (channels 16,32):



training accuracy: 89.26%

validation accuracy: 90.33%

best validation accuracy: 90.33% at epoch 10, loss: 0.2692



**gelu:**



k=3, p=1 (channels 16,32):



training accuracy: 89.35%

validation accuracy: 90.32%

best validation accuracy: 90.45% at epoch 9, loss: 0.2766





**3 BEST CNN configs:**



**1. Adam with Kaiming init**

**ReLU --> 91.37%**

**GELU --> 91.32%**

**LeakyReLU --> 91.22%**



**2. SGD with momentum + GELU --> 91.02%**



**3. Adam with xavier init + ReLU --> 90.98%**







**I'm going to try for these configs different CNN parameters:**



1. **Adam + Kaiming + ReLU --> 91.37%**



k=3, p=1 (channels 32,64):



training accuracy: 94.85%

validation accuracy: 91.55%

best validation accuracy: 92.20 at epoch 8, loss: 0.2284



k=5, p=2 (channels 16,32):



training accuracy: 93.61%

validation accuracy: 91.32%

best validation accuracy: 91.32% at epoch 10, loss: 0.2500



k=5, p=2 (channels 32,64):



training accuracy: 95.48%

validation accuracy: 91.47%

best validation accuracy: 91.68% at epoch 6, loss: 0.2365



**2. Adam + Kaiming + GELU --> 91.32%**



k=3, p=1 (channels 32,64):



training accuracy: 94.59%

validation accuracy: 91.48%

best validation accuracy: 91.87% at epoch 9, loss: 0.2409



k=5, p=2 (channels 16,32):



training accuracy: 93.67%

validation accuracy: 91.25%

best validation accuracy: 91.25% at epoch 10, loss: 0.2550



k=5, p=2 (channels 32,64):



training accuracy: 95.72%

validation accuracy: **92.00%**

best validation accuracy: 92.00% at epoch 10, loss: 0.2427



**3. Adam + Kaiming + LeakyReLU --> 91.22%**



k=3, p=1 (channels 32,64):



training accuracy: 94.85%

validation accuracy: **91.70%**

best validation accuracy: 92.08% at epoch 8, loss: 0.2303



k=5, p=2 (channels 16,32):



training accuracy: 93.59%

validation accuracy: 91.05%

best validation accuracy: 91.05% at epoch 10, loss: 0.2512



k=5, p=2 (channels 32,64):



training accuracy: 95.53%

validation accuracy: **91.93%**

best validation accuracy: 91.93% at epoch 10, loss: 0.2423



**4. SGD + momentum + GELU --> 91.02%**



k=3, p=1 (channels 32,64):



training accuracy: 92.34%

validation accuracy: 90.72%

best validation accuracy: 91.05% at epoch 6, loss: 0.2617



k=5, p=2 (channels 16,32): **FAILED probably due to big lr**



training accuracy: 9.94%

validation accuracy: 10.18%

best validation accuracy: 10.18% at epoch 10, loss: 2.3038



k=5, p=2 (channels 32,64): **FAILED probably due to big lr**



training accuracy: 9.78%

validation accuracy: 9.68%

best validation accuracy: 10.18% at epoch 4, loss: 2.3075



**5. Adam + Xavier + ReLU --> 90.98%**



k=3, p=1 (channels 32,64):



training accuracy: 93.23%

validation accuracy: 90.37%

best validation accuracy: 91.25% at epoch 7, loss: 0.2578



k=5, p=2 (channels 16,32):



training accuracy: 92.39%

validation accuracy: 91.07%

best validation accuracy: 91.07% at epoch 10, loss: 0.2559



k=5, p=2 (channels 32,64):



training accuracy: 94.13%

validation accuracy: **91.68%**

best validation accuracy: 91.68% at epoch 10, loss: 0.2356







**BEST CONFIGS OVERALL:**





**1. GELU + Adam (lr = 0.001) --> 90.52%**

**test accuracy --> 89.16% (20 epochs --> 89.51%)**



**2. GELU + AdamW (lr = 0.001, weight decay = 0.0001) --> 90.53%**

**test accuracy --> 89.08%**



**3. GELU + Adam (lr = 0.001) + Kaiming init --> 90.15% (9 epochs)**

**test accuracy --> 88.49%**



**4. Adam + Kaiming + GELU, k=5, channels (32,64) --> 92.00%**

**test accuracy --> 91.58%**



**5. Adam + Kaiming + LeakyReLU, k=5, channels (32,64) --> 91.93%**

**test accuracy --> 91.28%**



**6. Adam + Kaiming + LeakyReLU, k=3, channels (32,64) --> 91.70%**

**test accuracy --> 91.53%**



**7. Adam + Xavier + ReLU, k=5, channels (32,64) --> 91.68%**

**test accuracy --> 91.24%**





**3 configs for CIFAR-10:**



**1. CNN, Adam + Kaiming + GELU, k=5, channels (32,64) --> 92.00%**

**test accuracy --> 91.58%**

**2. CNN, Adam + Kaiming + LeakyReLU, k=3, channels (32,64) --> 91.70% (choosing this because it has different kernel size)**

**test accuracy --> 91.53%**

**3. CNN, Adam + Xavier + ReLU, k=5, channels (32,64) --> 91.68%**

**test accuracy --> 91.24%**



**CIFAR-10:**



1. **CNN, Adam + Kaiming + GELU, k=5, channels (32,64)**



**10 epochs:**

training accuracy: 81.34%

training loss: 0.5382

validation accuracy: 69.80%

validation loss: 0.9541

minimum validation loss: 0.9079 at epoch 6

test accuracy: 69.57%



**2. CNN, Adam + Kaiming + LeakyReLU, k=3, channels (32,64)**



**10 epochs:**

training accuracy: 76.98%

training loss: 0.6712

validation accuracy: 69.76%

validation loss: 0.8910

test accuracy: 69.41%



**3. CNN, Adam + Xavier + ReLU, k=5, channels (32,64)**



**10 epochs:**

training accuracy: 78.98%

training loss: 0.6140

validation accuracy: 70.80%

validation loss: 0.8598

minimum validation loss: 0.8403 at epoch 7

test accuracy: 70.15%





**edited later:
I will do a small learning rate sweep for the FASHION-MNIST best configuration:**


**CNN, Adam + Kaiming + GELU, k=5, channels (32,64):**



**lr = 0.001:**
training accuracy: 95.72%

validation accuracy: 92.00%



**lr = 0.0001:**
training accuracy: 90.39%

validation accuracy: 89.68%



**lr = 0.01:**
training accuracy: 91.39%

validation accuracy: 89.47%







