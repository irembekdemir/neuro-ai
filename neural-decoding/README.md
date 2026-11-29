# Neural Decoding

This directory contains data-driven projects for neural decoding.

## Population Vector Decoding

The first implementation uses synthetic motor-cortex activity to estimate a
movement direction from a population of neurons.

### Model

Each neuron has a preferred direction. Its firing rate is higher near that
direction and lower away from it:

```text
rate = baseline + gain * cos(direction - preferred_direction)
count ~ Poisson(rate)
```

The decoded vector is the sum of each preferred-direction vector weighted by
the sampled spike count:

```text
population_vector = sum(spike_count * preferred_direction_unit_vector)
```

### Run

```bash
python -m pip install numpy matplotlib
python neural-decoding/population_vector.py
```

The script prints the mean circular error and saves two plots:

- `neural-decoding/plots/population_vectors.png`
- `neural-decoding/plots/tuning_curves.png`

## Next steps

- Add training and cross-validation
- Compare population vectors with linear and logistic decoders
- Add synthetic extracellular spike-waveform generation
- Implement spike sorting with PCA and K-Means/GMM
