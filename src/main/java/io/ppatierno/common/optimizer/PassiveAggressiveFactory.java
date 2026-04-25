/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.common.optimizer;

import ai.djl.training.tracker.Tracker;

/**
 * Factory class for creating {@link PassiveAggressive} optimizer instances with common configurations.
 *
 * <p>This factory provides convenient methods for creating PassiveAggressive optimizers without
 * needing to use the builder pattern for common use cases.
 *
 * <p><b>Usage Examples:</b>
 * <pre>{@code
 * // Create with default settings (PA-I variant, C=1.0, learning rate=1.0)
 * Optimizer optimizer = PassiveAggressiveFactory.createDefault();
 *
 * // Create with custom aggressiveness
 * Optimizer optimizer = PassiveAggressiveFactory.createWithAggressiveness(0.5f);
 *
 * // Create with specific variant
 * Optimizer optimizer = PassiveAggressiveFactory.createWithVariant(
 *     PassiveAggressive.PassiveAggressiveVariant.PA_II, 2.0f);
 * }</pre>
 */
public final class PassiveAggressiveFactory {

    private PassiveAggressiveFactory() {
        // Utility class, prevent instantiation
    }

    /**
     * Creates a PassiveAggressive optimizer with default settings.
     *
     * <p>Default configuration:
     * <ul>
     *   <li>Variant: PA-I (recommended for most use cases)
     *   <li>Aggressiveness (C): 1.0
     *   <li>Learning rate: 1.0 (fixed)
     * </ul>
     *
     * <p>This is the recommended starting point for most applications.
     *
     * @return a new {@link PassiveAggressive} optimizer with default settings
     */
    public static PassiveAggressive createDefault() {
        return PassiveAggressive.builder()
                .optLearningRateTracker(Tracker.fixed(1.0f))
                .optAggressiveness(1.0f)
                .optVariant(PassiveAggressive.PassiveAggressiveVariant.PA_I)
                .build();
    }

    /**
     * Creates a PassiveAggressive optimizer with custom aggressiveness parameter.
     *
     * <p>Uses PA-I variant with the specified aggressiveness value.
     *
     * <p>Aggressiveness parameter guidelines:
     * <ul>
     *   <li>Higher values (e.g., 10.0): More aggressive updates, faster learning, less stable
     *   <li>Lower values (e.g., 0.1): More conservative updates, slower learning, more stable
     *   <li>Default (1.0): Balanced approach, works well for many problems
     * </ul>
     *
     * @param aggressiveness the aggressiveness parameter C (must be positive)
     * @return a new {@link PassiveAggressive} optimizer with the specified aggressiveness
     * @throws IllegalArgumentException if aggressiveness is not positive
     */
    public static PassiveAggressive createWithAggressiveness(float aggressiveness) {
        return PassiveAggressive.builder()
                .optLearningRateTracker(Tracker.fixed(1.0f))
                .optAggressiveness(aggressiveness)
                .optVariant(PassiveAggressive.PassiveAggressiveVariant.PA_I)
                .build();
    }

    /**
     * Creates a PassiveAggressive optimizer with a specific variant and aggressiveness.
     *
     * <p>Variant descriptions:
     * <ul>
     *   <li>PA: Original algorithm with unbounded updates (use with caution)
     *   <li>PA-I: Bounded updates with soft margin (recommended)
     *   <li>PA-II: Alternative formulation with squared slack penalty
     * </ul>
     *
     * @param variant the PassiveAggressive variant to use
     * @param aggressiveness the aggressiveness parameter C (must be positive)
     * @return a new {@link PassiveAggressive} optimizer with the specified configuration
     * @throws IllegalArgumentException if aggressiveness is not positive
     */
    public static PassiveAggressive createWithVariant(
            PassiveAggressive.PassiveAggressiveVariant variant, float aggressiveness) {
        return PassiveAggressive.builder()
                .optLearningRateTracker(Tracker.fixed(1.0f))
                .optAggressiveness(aggressiveness)
                .optVariant(variant)
                .build();
    }

    /**
     * Creates a PassiveAggressive optimizer with full customization.
     *
     * <p>This method allows complete control over all optimizer parameters.
     *
     * @param learningRate the fixed learning rate
     * @param aggressiveness the aggressiveness parameter C (must be positive)
     * @param variant the PassiveAggressive variant to use
     * @return a new {@link PassiveAggressive} optimizer with the specified configuration
     * @throws IllegalArgumentException if aggressiveness is not positive or learningRate is not positive
     */
    public static PassiveAggressive createCustom(
            float learningRate,
            float aggressiveness,
            PassiveAggressive.PassiveAggressiveVariant variant) {
        if (learningRate <= 0) {
            throw new IllegalArgumentException("Learning rate must be positive");
        }
        return PassiveAggressive.builder()
                .optLearningRateTracker(Tracker.fixed(learningRate))
                .optAggressiveness(aggressiveness)
                .optVariant(variant)
                .build();
    }

    /**
     * Creates a PassiveAggressive optimizer for conservative learning.
     *
     * <p>Configuration optimized for stability:
     * <ul>
     *   <li>Variant: PA-I
     *   <li>Aggressiveness: 0.1 (conservative)
     *   <li>Learning rate: 0.5 (reduced)
     * </ul>
     *
     * <p>Use this when you need stable, gradual learning or when dealing with noisy data.
     *
     * @return a new {@link PassiveAggressive} optimizer configured for conservative learning
     */
    public static PassiveAggressive createConservative() {
        return PassiveAggressive.builder()
                .optLearningRateTracker(Tracker.fixed(0.5f))
                .optAggressiveness(0.1f)
                .optVariant(PassiveAggressive.PassiveAggressiveVariant.PA_I)
                .build();
    }

    /**
     * Creates a PassiveAggressive optimizer for aggressive learning.
     *
     * <p>Configuration optimized for fast adaptation:
     * <ul>
     *   <li>Variant: PA-I
     *   <li>Aggressiveness: 10.0 (aggressive)
     *   <li>Learning rate: 1.0 (standard)
     * </ul>
     *
     * <p>Use this when you need fast adaptation to new patterns or when data is clean and reliable.
     *
     * @return a new {@link PassiveAggressive} optimizer configured for aggressive learning
     */
    public static PassiveAggressive createAggressive() {
        return PassiveAggressive.builder()
                .optLearningRateTracker(Tracker.fixed(1.0f))
                .optAggressiveness(10.0f)
                .optVariant(PassiveAggressive.PassiveAggressiveVariant.PA_I)
                .build();
    }
}
