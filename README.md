# Learning Rate Scheduling Techniques in PyTorch

This project documents my hands-on exploration of **learning rate scheduling strategies in PyTorch**. The goal of this work is to understand how different learning rate schedules modify the optimizer’s behavior during training and how they influence convergence, stability, and performance.

---

## Objective

The objective of this work is to:
- Study how learning rate schedules evolve over epochs or steps
- Understand when and why learning rates should be increased or decreased
- Visualize learning rate changes for different schedulers
- Explore both epoch-based and metric-based scheduling strategies

---

## Base Setup

- A simple `nn.Linear` model is used for demonstration
- Optimizer: `SGD` with an initial learning rate
- Schedulers are applied independently to isolate their behavior
- Dummy optimization steps are performed to observe learning rate changes

---

## 1. Exponential Learning Rate Scheduler

- Implemented using `ExponentialLR`
- Learning rate decays multiplicatively by a fixed factor (`gamma = 0.95`) every epoch
- Demonstrated smooth but continuous decay of learning rate
- Observed that aggressive decay can reduce the learning rate too quickly

---

## 2. Cosine Annealing Learning Rate

- Implemented using `CosineAnnealingLR`
- Learning rate follows a cosine curve from initial value to minimum
- Starts with faster learning and gradually slows down
- Learning rate evolution is stored and visualized using matplotlib

This shows how cosine annealing provides smooth decay without abrupt drops.

---

## 3. Cosine Annealing with Warm Restarts

- Implemented using `CosineAnnealingWarmRestarts`
- Learning rate periodically restarts to a higher value after reaching a minimum
- Parameters explored:
  - `T_0`: number of epochs for the first cycle
  - `T_mult`: cycle length multiplier
- Visualized cyclic learning rate behavior

This approach helps escape local minima by periodically increasing the learning rate.

---

## 4. Reduce Learning Rate on Plateau

- Implemented using `ReduceLROnPlateau`
- Learning rate is reduced based on stagnation in monitored metric
- Simulated loss values are used to demonstrate scheduler behavior
- Parameters explored:
  - `patience`
  - `factor`
  - `threshold`
  - `min_lr`

This scheduler adapts learning rate based on model performance rather than epoch count.

---

## 5. Linear Warmup Scheduler

- Implemented using `LinearLR`
- Learning rate increases gradually from a lower value to the base learning rate
- Warmup is applied over a fixed number of iterations
- Helps prevent unstable updates at the beginning of training

---

## 6. Custom Warmup using LambdaLR

- Implemented using `LambdaLR`
- Custom function defines learning rate scaling logic
- Linear warmup is applied for initial epochs
- Learning rate remains constant after warmup phase
- Learning rate evolution is visualized

This demonstrates full control over learning rate scheduling logic.

---

## 7. One Cycle Learning Rate Policy

- Implemented using `OneCycleLR`
- Learning rate increases to a maximum and then decays
- Momentum is adjusted inversely with learning rate
- Parameters explored:
  - `max_lr`
  - `pct_start`
  - `div_factor`
  - `final_div_factor`
- Learning rate and momentum are visualized together

This shows coordinated control of learning rate and momentum during training.

---


## Key Observations

- Fixed decay schedules can reduce learning rates too aggressively
- Cosine-based schedules provide smoother transitions
- Warm restarts help recover from local minima
- Metric-based schedulers adapt learning rate based on performance
- Warmup prevents unstable updates at early training stages
- OneCycleLR jointly optimizes learning rate and momentum

---

## Conclusion

This project provides a comprehensive exploration of learning rate scheduling techniques in PyTorch. By implementing, simulating, and visualizing multiple schedulers, I developed a clear understanding of how learning rate policies influence optimization dynamics and training stability.

These schedulers are essential tools for training deep learning models efficiently and reliably.

---
