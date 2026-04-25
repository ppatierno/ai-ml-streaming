/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.common.optimizer;

import ai.djl.ndarray.NDArray;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.ParameterTracker;
import ai.djl.training.tracker.Tracker;

/**
 * {@code PassiveAggressive} is an online learning optimizer.
 *
 * <p>The Passive Aggressive algorithm is designed for online learning scenarios where data arrives
 * sequentially. It remains "passive" when predictions are correct and becomes "aggressive" when
 * predictions are wrong, making large updates to correct mistakes.
 *
 * <p><b>Important:</b> This optimizer works best with <b>linear models</b> (single-layer
 * classifiers). It is not recommended for multi-layer neural networks (MLPs) or deep learning
 * models. For those, use {@link ai.djl.training.optimizer.Adam} or {@link ai.djl.training.optimizer.Sgd} instead.
 *
 * <p>There are three variants:
 *
 * <ul>
 *   <li>PA (Passive Aggressive): No regularization, unbounded updates
 *   <li>PA-I: Soft margin with slack variable, bounded updates with parameter C (recommended)
 *   <li>PA-II: Alternative formulation with squared slack penalty
 * </ul>
 *
 * <p>The update rule for PA-I is:<br>
 * \( loss = max(0, 1 - y * (w · x)) \)<br>
 * \( tau = min(C, loss / ||x||^2) \)<br>
 * \( w = w + tau * y * x \)<br>
 *
 * <p>For PA-II:<br>
 * \( tau = loss / (||x||^2 + 1/(2*C)) \)<br>
 *
 * <p>This implementation adapts the PA algorithm for gradient-based training by using the gradient
 * norm as a proxy for the loss and the squared gradient norm for the feature norm. This approach
 * works well for linear models but does not provide the expected behavior for multi-layer networks.
 *
 * <p><b>Best Use Cases:</b>
 *
 * <ul>
 *   <li>Linear classification (e.g., logistic regression, linear SVM)
 *   <li>Text classification with sparse features
 *   <li>Online learning with streaming data
 *   <li>Binary and multi-class classification
 * </ul>
 *
 * @see <a href="https://jmlr.csail.mit.edu/papers/volume7/crammer06a/crammer06a.pdf">Online
 *     Passive-Aggressive Algorithms (Crammer et al., 2006)</a>
 */
public class PassiveAggressive extends Optimizer {

    private ParameterTracker learningRateTracker;
    private float aggressiveness;
    private PassiveAggressiveVariant variant;

    /** Enum for Passive Aggressive algorithm variants. */
    public enum PassiveAggressiveVariant {
        /** PA: Original algorithm with no regularization. */
        PA,
        /** PA-I: Soft margin variant with bounded updates. */
        PA_I,
        /** PA-II: Alternative formulation with squared slack penalty. */
        PA_II
    }

    /**
     * Creates a new instance of {@code PassiveAggressive}.
     *
     * @param builder the builder to create a new instance of {@link PassiveAggressive}
     */
    protected PassiveAggressive(Builder builder) {
        super(builder);
        this.learningRateTracker = builder.learningRateTracker;
        this.aggressiveness = builder.aggressiveness;
        this.variant = builder.variant;
    }

    /** {@inheritDoc} */
    @Override
    public void update(String parameterId, NDArray weight, NDArray grad) {
        float learningRate = learningRateTracker.getNewValue(parameterId, updateCount(parameterId));

        // Apply gradient clipping if specified
        NDArray clippedGrad = grad;
        if (clipGrad > 0) {
            clippedGrad = grad.clip(-clipGrad, clipGrad);
        }

        // Apply gradient rescaling if specified
        if (rescaleGrad != 1.0f) {
            clippedGrad = clippedGrad.mul(rescaleGrad);
        }

        // Calculate the loss (approximated by gradient norm)
        // In online learning, the gradient magnitude indicates prediction error
        NDArray gradNorm = clippedGrad.square().sum().sqrt();
        float loss = gradNorm.getFloat();

        // Calculate tau (step size) based on variant
        float tau;
        switch (variant) {
            case PA:
                // Original PA: unbounded update
                // tau = loss / ||grad||^2
                NDArray gradSquaredNorm = clippedGrad.square().sum();
                float denominator = gradSquaredNorm.getFloat() + 1e-8f; // Add epsilon for stability
                tau = loss / denominator;
                gradSquaredNorm.close();
                break;

            case PA_I:
                // PA-I: bounded update with aggressiveness parameter C
                // tau = min(C, loss / ||grad||^2)
                NDArray gradSquaredNormI = clippedGrad.square().sum();
                float denominatorI = gradSquaredNormI.getFloat() + 1e-8f;
                tau = Math.min(aggressiveness, loss / denominatorI);
                gradSquaredNormI.close();
                break;

            case PA_II:
                // PA-II: alternative formulation
                // tau = loss / (||grad||^2 + 1/(2*C))
                NDArray gradSquaredNormII = clippedGrad.square().sum();
                float denominatorII =
                        gradSquaredNormII.getFloat() + 1.0f / (2.0f * aggressiveness) + 1e-8f;
                tau = loss / denominatorII;
                gradSquaredNormII.close();
                break;

            default:
                tau = 0;
        }

        gradNorm.close();

        // Apply weight decay if specified
        if (getWeightDecay() > 0) {
            weight.subi(weight.mul(getWeightDecay() * learningRate));
        }

        // Update weights: w = w - (learningRate * tau) * grad
        // The negative sign is because grad points in the direction of increasing loss
        float effectiveLearningRate = learningRate * tau;
        weight.subi(clippedGrad.mul(effectiveLearningRate));

        // Clean up if we created a new array for clipping
        if (clippedGrad != grad) {
            clippedGrad.close();
        }
    }

    /**
     * Creates a builder to build a {@code PassiveAggressive}.
     *
     * @return a new builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /** The Builder to construct a {@link PassiveAggressive} object. */
    public static final class Builder extends OptimizerBuilder<Builder> {

        private ParameterTracker learningRateTracker = Tracker.fixed(1.0f);
        private float aggressiveness = 1.0f;
        private PassiveAggressiveVariant variant = PassiveAggressiveVariant.PA_I;

        Builder() {}

        /** {@inheritDoc} */
        @Override
        protected Builder self() {
            return this;
        }

        /**
         * Sets the {@link ParameterTracker} for this optimizer.
         *
         * @param learningRateTracker the {@link ParameterTracker} to be set
         * @return this {@code Builder}
         */
        public Builder optLearningRateTracker(ParameterTracker learningRateTracker) {
            this.learningRateTracker = learningRateTracker;
            return this;
        }

        /**
         * Sets the aggressiveness parameter C.
         *
         * <p>This parameter controls how aggressive the algorithm is in correcting mistakes:
         *
         * <ul>
         *   <li>Higher values (e.g., 10.0) allow larger updates, more aggressive learning
         *   <li>Lower values (e.g., 0.1) constrain updates, more conservative learning
         *   <li>Default is 1.0, which works well for many problems
         * </ul>
         *
         * @param aggressiveness the aggressiveness parameter (must be positive)
         * @return this {@code Builder}
         */
        public Builder optAggressiveness(float aggressiveness) {
            if (aggressiveness <= 0) {
                throw new IllegalArgumentException("Aggressiveness must be positive");
            }
            this.aggressiveness = aggressiveness;
            return this;
        }

        /**
         * Sets the variant of the Passive Aggressive algorithm.
         *
         * @param variant the variant to use (PA, PA_I, or PA_II)
         * @return this {@code Builder}
         */
        public Builder optVariant(PassiveAggressiveVariant variant) {
            this.variant = variant;
            return this;
        }

        /**
         * Builds a {@link PassiveAggressive} optimizer.
         *
         * @return the {@link PassiveAggressive} optimizer
         */
        public PassiveAggressive build() {
            return new PassiveAggressive(this);
        }
    }
}
