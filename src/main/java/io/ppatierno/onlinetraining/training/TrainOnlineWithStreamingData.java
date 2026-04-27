/*
 * Copyright Paolo Patierno.
 * License: Apache License 2.0 (see the file LICENSE or http://apache.org/licenses/LICENSE-2.0.html).
 */
package io.ppatierno.onlinetraining.training;

import ai.djl.Model;
import ai.djl.basicmodelzoo.basic.Mlp;
import ai.djl.metric.Metrics;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.EasyTrain;
import ai.djl.training.Trainer;
import ai.djl.training.dataset.Batch;
import ai.djl.training.evaluator.Accuracy;
import ai.djl.training.listener.TrainingListener;
import ai.djl.training.loss.Loss;
import io.ppatierno.common.datasource.DataSource;
import io.ppatierno.common.datasource.DataSourceFactory;
import io.ppatierno.common.optimizer.PassiveAggressiveFactory;
import io.ppatierno.common.util.Arguments;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

/**
 * An example of online learning with streaming data.
 *
 * <p>This example demonstrates how to perform incremental training with DJL where data arrives in
 * a stream rather than being loaded as a complete dataset. This is useful for scenarios like:
 *
 * <ul>
 *   <li>Real-time learning from user interactions
 *   <li>Processing continuous sensor data
 *   <li>Updating models with new data without retraining from scratch
 *   <li>Memory-constrained environments where full dataset cannot be loaded
 * </ul>
 *
 * <p>The key differences from traditional batch training:
 *
 * <ul>
 *   <li>No epoch-based outer loop - processes a continuous stream of data
 *   <li>Manual batch creation from streaming data
 *   <li>Periodic checkpointing instead of epoch-based saving
 *   <li>Optimizer state is preserved across batches automatically
 * </ul>
 */
public final class TrainOnlineWithStreamingData {

    private static final Logger logger =
            LoggerFactory.getLogger(TrainOnlineWithStreamingData.class);

    private static final int INPUT_SIZE = 784; // 28x28 images flattened
    private static final int NUM_CLASSES = 10; // digits 0-9
    private static final int CHECKPOINT_FREQUENCY = 20; // Save every 20 batches to show gradual improvement

    private TrainOnlineWithStreamingData() {}

    public static void main(String[] args) throws IOException {
        TrainOnlineWithStreamingData.runExample(args);
    }

    public static void runExample(String[] args) throws IOException {
        Arguments arguments = new Arguments().parseArgs(args);
        if (arguments == null) {
            return;
        }

        try (Model model = Model.newInstance("online-mlp", arguments.getEngine())) {
            // ============================================================================
            // ARCHITECTURE SELECTION
            // ============================================================================
            // Choose the model architecture based on your optimizer choice:
            //
            // Option 1: MLP (Multi-Layer Perceptron) - USE WITH ADAM OPTIMIZER (ACTIVE)
            // - Best for: Complex non-linear patterns, general-purpose learning
            // - Layers: Input -> 128 -> 64 -> Output
            Block block = new Mlp(INPUT_SIZE, NUM_CLASSES, new int[] {128, 64});

            // Option 2: LINEAR (Single Layer) - USE WITH PASSIVEAGGRESSIVE OPTIMIZER (COMMENTED)
            // - Best for: Linearly separable problems, online learning, streaming data
            // - Layers: Input -> Output (direct linear transformation)
            // - To use this, comment out the MLP line above and uncomment the line below:
            // Block block = new SequentialBlock().add(Linear.builder().setUnits(NUM_CLASSES).build());

            model.setBlock(block);

            // ============================================================================
            // OPTIMIZER SELECTION
            // ============================================================================
            // Choose the optimizer that matches your architecture:
            //
            // Option 1: ADAM OPTIMIZER (default, ACTIVE) - USE WITH MLP
            // - Adaptive learning rates with momentum
            // - Works well with deep networks
            // - General-purpose optimizer
            DefaultTrainingConfig config =
                    new DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
                            .addEvaluator(new Accuracy())
                            .optDevices(arguments.getMaxGpus())
                            .addTrainingListeners(TrainingListener.Defaults.logging(arguments.getOutputDir()));
                            
            // Option 2: PASSIVEAGGRESSIVE OPTIMIZER (COMMENTED) - USE WITH LINEAR MODEL
            // - Designed for online learning scenarios
            // - Passive when predictions are correct, aggressive when wrong
            // - Best with linear models (single-layer classifiers)
            // - PA-I variant recommended (bounded updates)
            //
            // To use PassiveAggressive:
            // 1. Comment out the MLP block above and uncomment the SequentialBlock with Linear
            // 2. Comment out the Adam config above
            // 3. Uncomment the PassiveAggressive config below:
            //
            // DefaultTrainingConfig config =
            //         new DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
            //                 .addEvaluator(new Accuracy())
            //                 .optOptimizer(PassiveAggressiveFactory.createDefault())
            //                 .optDevices(arguments.getMaxGpus())
            //                 .addTrainingListeners(TrainingListener.Defaults.logging(arguments.getOutputDir()));
            //
            // Advanced PassiveAggressive configurations:
            // - Conservative learning: PassiveAggressiveFactory.createConservative()
            // - Aggressive learning: PassiveAggressiveFactory.createAggressive()
            // - Custom aggressiveness: PassiveAggressiveFactory.createWithAggressiveness(0.5f)
            // ============================================================================

            try (Trainer trainer = model.newTrainer(config)) {
                trainer.setMetrics(new Metrics());

                // Initialize model with input shape
                Shape inputShape = new Shape(1, INPUT_SIZE);
                trainer.initialize(inputShape);

                // Load checkpoint if resuming training
                Path checkpointDir = Paths.get(arguments.getOutputDir(), "checkpoints");
                logger.info("Checkpoint directory: {}", checkpointDir.toAbsolutePath());
                if (Files.exists(checkpointDir)) {
                    try {
                        model.load(checkpointDir, "online-mlp");
                        logger.info("Resumed training from checkpoint");
                    } catch (Exception e) {
                        logger.info("No valid checkpoint found, starting fresh");
                    }
                }

                // Simulate streaming data and perform online learning
                performOnlineLearning(
                        trainer,
                        model,
                        arguments.getBatchSize(),
                        arguments.getLimit(),
                        checkpointDir);
            }
        }
    }

    /**
     * Performs online learning by processing data from a streaming data source.
     *
     * @param trainer the trainer to use for training
     * @param model the model being trained
     * @param batchSize the size of mini-batches to create from streaming data
     * @param maxBatches maximum number of batches to process (for testing)
     * @param checkpointDir directory to save checkpoints
     * @throws IOException if checkpoint saving fails
     */
    private static void performOnlineLearning(
            Trainer trainer, Model model, int batchSize, long maxBatches, Path checkpointDir)
            throws IOException {

        logger.info("Starting online learning with batch size: {}", batchSize);

        // Create data stream based on configuration
        // To use Kafka instead of default, replace with:
        DataSource dataStream = DataSourceFactory.createKafka(
            "localhost:9092", "training-data", "training-group", batchSize);
        //DataSource dataStream = DataSourceFactory.createDefault(batchSize);

        try {
            int batchCount = 0;
            long totalSamples = 0;

            // Main online learning loop - no epochs, just continuous processing
            while (dataStream.hasNext() && batchCount < maxBatches) {
                // Get next batch from stream
                try (Batch batch = dataStream.nextBatch(trainer.getManager())) {

                    // Train on this batch
                    EasyTrain.trainBatch(trainer, batch);

                    // Update model parameters
                    trainer.step();

                    batchCount++;
                    totalSamples += batch.getSize();

                    // Log progress
                    if (batchCount % 10 == 0) {
                        logger.info(
                                "Batch {}: Processed {} samples total",
                                batchCount,
                                totalSamples);
                    }

                    // Periodic checkpoint saving
                    if (batchCount % CHECKPOINT_FREQUENCY == 0) {
                        saveCheckpoint(model, checkpointDir, batchCount, totalSamples);
                    }

                    // Batch is automatically closed by try-with-resources
                }
            }

            // Final checkpoint
            saveCheckpoint(model, checkpointDir, batchCount, totalSamples);
            logger.info(
                    "Online learning completed. Processed {} batches, {} total samples",
                    batchCount,
                    totalSamples);
        } finally {
            // Clean up data source resources
            dataStream.close();
        }
    }

    /**
     * Saves a model checkpoint.
     *
     * @param model the model to save
     * @param checkpointDir directory to save checkpoint
     * @param batchCount current batch count
     * @param totalSamples total samples processed
     * @throws IOException if saving fails
     */
    private static void saveCheckpoint(
            Model model, Path checkpointDir, int batchCount, long totalSamples)
            throws IOException {
        Files.createDirectories(checkpointDir);
        model.setProperty("BatchCount", String.valueOf(batchCount));
        model.setProperty("TotalSamples", String.valueOf(totalSamples));
        model.save(checkpointDir, "online-mlp");
        logger.info("Checkpoint saved at batch {} ({} samples)", batchCount, totalSamples);
    }

}

