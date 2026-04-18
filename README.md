# AI/ML Streaming Examples with DJL

This project demonstrates online learning and inference with streaming data using the Deep Java Library (DJL). It contains two complementary examples that showcase real-time model training and inference scenarios.

## Overview

### TrainOnlineWithStreamingData
Demonstrates incremental training where data arrives in a continuous stream rather than as a complete dataset. This is useful for:
- Real-time learning from user interactions
- Processing continuous sensor data
- Updating models with new data without retraining from scratch
- Memory-constrained environments where full dataset cannot be loaded

### InferenceWithStreamingCheckpoints
Monitors a checkpoint directory and runs inference as new model checkpoints become available. This demonstrates:
- Hot-swapping models without restarting the application
- Tracking model performance improvements over time
- Running inference on a fixed set of samples to show progressive improvement

## Prerequisites

- Java 21 or higher
- Maven 3.6 or higher
- At least 4GB of RAM

## Project Structure

```
ai-ml-streaming/
├── pom.xml
├── README.md
└── src/
    └── main/
        └── java/
            └── io/
                └── ppatierno/
                    ├── common/                    # Shared utilities and interfaces
                    │   ├── datasource/
                    │   │   ├── DataSource.java
                    │   │   ├── DataSourceFactory.java
                    │   │   ├── InferenceDataSource.java
                    │   │   └── InferenceDataSourceFactory.java
                    │   └── util/
                    │       └── Arguments.java
                    └── onlinetraining/            # Online training example
                        ├── training/
                        │   ├── TrainOnlineWithStreamingData.java
                        │   ├── DefaultDataSource.java
                        │   └── KafkaDataSource.java
                        ├── inference/
                        │   ├── InferenceWithStreamingCheckpoints.java
                        │   ├── DefaultInferenceDataSource.java
                        │   └── KafkaInferenceDataSource.java
                        └── producer/
                            ├── TrainingDataProducer.java
                            └── InferenceDataProducer.java
```

## Building the Project

```bash
mvn clean package
```

This will:
1. Download all dependencies (including DJL and PyTorch native libraries)
2. Compile the Java sources
3. Create a fat JAR with all dependencies included

## Running the Examples

### Option 1: Using Maven Exec Plugin

#### Run Training Example
```bash
mvn exec:java -Dexec.mainClass="io.ppatierno.onlinetraining.training.TrainOnlineWithStreamingData" -Dexec.args="--max-batches 100 --batch-size 32 --output-dir build/model"
```

#### Run Inference Example (in a separate terminal)
```bash
mvn exec:java -Dexec.mainClass="io.ppatierno.onlinetraining.inference.InferenceWithStreamingCheckpoints" -Dexec.args="--output-dir build/model"
```

### Option 2: Using the Fat JAR

#### Run Training Example
```bash
java -cp target/ai-ml-streaming-1.0.0-SNAPSHOT.jar io.ppatierno.onlinetraining.training.TrainOnlineWithStreamingData --max-batches 100 --batch-size 32 --output-dir build/model
```

#### Run Inference Example (in a separate terminal)
```bash
java -cp target/ai-ml-streaming-1.0.0-SNAPSHOT.jar io.ppatierno.onlinetraining.inference.InferenceWithStreamingCheckpoints --output-dir build/model
```

## Command Line Arguments

Both examples support the following arguments:

| Argument | Description | Default |
|----------|-------------|---------|
| `--batch-size` | Size of mini-batches | 32 |
| `--max-batches` | Maximum number of batches to process | Long.MAX_VALUE |
| `--output-dir` | Directory to save model checkpoints | build/model |
| `--engine` | DJL engine to use (PyTorch, MXNet, TensorFlow) | PyTorch |
| `--max-gpus` | Maximum number of GPUs to use | 0 (CPU only) |
| `--help` | Print help message | - |

## Example Workflow

1. **Start the training process** in one terminal:
   ```bash
   mvn exec:java -Dexec.mainClass="io.ppatierno.onlinetraining.training.TrainOnlineWithStreamingData" \
     -Dexec.args="--max-batches 200 --batch-size 32 --output-dir build/model"
   ```

2. **Start the inference monitoring** in another terminal:
   ```bash
   mvn exec:java -Dexec.mainClass="io.ppatierno.onlinetraining.inference.InferenceWithStreamingCheckpoints" \
     -Dexec.args="--output-dir build/model"
   ```

3. **Observe the results**:
   - The training process will save checkpoints every 20 batches
   - The inference process will detect new checkpoints and evaluate them
   - You'll see the model accuracy improve over time as training progresses

## How It Works

### Training Process
1. Initializes a simple Multi-Layer Perceptron (MLP) model
2. Simulates streaming data arrival (in production, this would be real streaming data from Kafka, Kinesis, etc.)
3. Trains on each batch as it arrives
4. Saves checkpoints periodically with metadata (batch count, total samples)
5. Preserves optimizer state across batches automatically

### Inference Process
1. Monitors the checkpoint directory for changes
2. Loads new checkpoints as they become available
3. Runs inference on a fixed set of 1000 samples for consistent evaluation
4. Tracks and displays accuracy improvements over time
5. Continues monitoring until interrupted (Ctrl+C)

## Key Features

- **No Epoch-Based Training**: Processes continuous data streams without traditional epoch loops
- **Automatic Checkpoint Management**: Periodic saving with metadata
- **Hot Model Swapping**: Load new models without restarting the inference service
- **Memory Efficient**: Processes data in batches, suitable for memory-constrained environments
- **Progress Tracking**: Real-time logging of training and inference progress

## Customization

### Using Real Streaming Data

Replace the `StreamingDataSource` class in `TrainOnlineWithStreamingData.java` with your actual data source:

```java
// Example: Kafka consumer
KafkaConsumer<String, byte[]> consumer = new KafkaConsumer<>(props);
consumer.subscribe(Arrays.asList("training-data"));

while (true) {
    ConsumerRecords<String, byte[]> records = consumer.poll(Duration.ofMillis(100));
    // Convert records to NDArray and create Batch
    // Train on batch
}
```

### Changing the Model Architecture

Modify the model creation in both classes:

```java
// Current: Simple MLP
Block block = new Mlp(INPUT_SIZE, NUM_CLASSES, new int[] {128, 64});

// Example: Deeper network
Block block = new Mlp(INPUT_SIZE, NUM_CLASSES, new int[] {256, 128, 64, 32});
```

## Troubleshooting

### Out of Memory Errors
- Reduce batch size: `--batch-size 16`
- Increase JVM heap: `export MAVEN_OPTS="-Xmx4g"`

### Slow Training
- Enable GPU: `--max-gpus 1`
- Increase batch size: `--batch-size 64`

### Checkpoint Not Found
- Ensure the training process has started and saved at least one checkpoint
- Check that both processes use the same `--output-dir`

## Dependencies

- **DJL Core**: 0.36.0
- **DJL PyTorch Engine**: 0.36.0
- **PyTorch Native**: 2.1.1
- **Apache Commons CLI**: 1.9.0
- **Log4j2**: 2.24.1
- **Gson**: 2.10.1

## License

This project uses code from the DJL examples, which is licensed under the Apache License 2.0.

## References

- [Deep Java Library (DJL)](https://djl.ai/)
- [DJL Documentation](https://docs.djl.ai/)
- [DJL GitHub Repository](https://github.com/deepjavalibrary/djl)
- [PyTorch](https://pytorch.org/)

## Contributing

Feel free to submit issues and enhancement requests!