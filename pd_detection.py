"""
Hybrid CNN-BiLSTM for Parkinson's Disease Detection Using Multimodal Speech Features
Complete implementation in a single file

Paper: Hybrid CNN-BLSTM Learning Framework for Parkinson's Disease Detection 
       Using Multimodal Speech Features
"""

import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks
import pywt
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
class Config:
    # Audio parameters
    SAMPLE_RATE = 16000
    LONG_DURATION = 4.0      # seconds
    SHORT_DURATION = 0.75    # seconds
    
    # Preprocessing
    BANDPASS_RANGE = (300, 3400)  # Hz
    WAVELET = 'db4'
    WAVELET_LEVEL = 4
    
    # Feature extraction
    N_MFCC = 13
    N_MELS = 64
    N_FFT = 512
    HOP_LENGTH = 256
    
    # Model architecture
    CNN_FILTERS = [32, 64, 128]
    BILSTM_UNITS = 128
    DENSE_UNITS = 64
    DROPOUT_RATE = 0.3
    
    # Training
    BATCH_SIZE = 64
    EPOCHS = 100
    LEARNING_RATE = 0.001
    PATIENCE = 10
    
    # Classes
    CLASSES = ['Normal', 'Mild', 'Moderate', 'Severe', 'Tremor-dominant']
    N_CLASSES = len(CLASSES)

# ============================================================================
# 2. AUDIO PREPROCESSING PIPELINE
# ============================================================================
class AudioPreprocessor:
    def __init__(self, sample_rate=Config.SAMPLE_RATE):
        self.sample_rate = sample_rate
    
    def load_audio(self, filepath):
        """Load and resample audio"""
        audio, sr = librosa.load(filepath, sr=self.sample_rate)
        return audio
    
    def wavelet_denoise(self, audio, wavelet=Config.WAVELET, level=Config.WAVELET_LEVEL):
        """Wavelet-based denoising using Daubechies-4"""
        coeffs = pywt.wavedec(audio, wavelet, level=level)
        # Soft thresholding
        coeffs[1:] = [pywt.threshold(c, value=np.std(c)*0.5, mode='soft') 
                     for c in coeffs[1:]]
        denoised = pywt.waverec(coeffs, wavelet)
        # Match original length
        return denoised[:len(audio)] if len(denoised) > len(audio) else np.pad(
            denoised, (0, len(audio)-len(denoised)))
    
    def apply_bandpass_filter(self, audio, lowcut=300, highcut=3400):
        """Butterworth bandpass filter (300-3400 Hz)"""
        nyquist = 0.5 * self.sample_rate
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(4, [low, high], btype='band')
        return filtfilt(b, a, audio)
    
    def normalize(self, audio):
        """Z-score normalization (Equation 6 from paper)"""
        return (audio - np.mean(audio)) / (np.std(audio) + 1e-8)
    
    def segment_audio(self, audio, duration=4.0, overlap=0.5):
        """Segment audio into overlapping windows"""
        segment_len = int(duration * self.sample_rate)
        overlap_len = int(segment_len * overlap)
        
        segments = []
        for start in range(0, len(audio)-segment_len+1, segment_len-overlap_len):
            segments.append(audio[start:start+segment_len])
        
        return np.array(segments)
    
    def extract_mfcc(self, audio, n_mfcc=Config.N_MFCC):
        """Extract MFCC features"""
        return librosa.feature.mfcc(
            y=audio, sr=self.sample_rate, n_mfcc=n_mfcc,
            n_fft=Config.N_FFT, hop_length=Config.HOP_LENGTH
        )
    
    def extract_mel_spectrogram(self, audio, n_mels=Config.N_MELS):
        """Extract mel spectrogram"""
        mel = librosa.feature.melspectrogram(
            y=audio, sr=self.sample_rate, n_mels=n_mels,
            n_fft=Config.N_FFT, hop_length=Config.HOP_LENGTH
        )
        return librosa.power_to_db(mel, ref=np.max)
    
    def extract_jitter_shimmer(self, audio):
        """Extract jitter and shimmer perturbation measures"""
        if len(audio) < 1000:
            return 0.0, 0.0
            
        # Find peaks (simulating pitch periods)
        peaks, _ = find_peaks(np.abs(audio), distance=100, height=np.std(audio)*0.5)
        
        if len(peaks) < 3:
            return 0.0, 0.0
        
        # Jitter: period-to-period variation
        periods = np.diff(peaks)
        jitter = np.std(periods) / (np.mean(periods) + 1e-8)
        
        # Shimmer: amplitude variation
        amplitudes = np.abs(audio[peaks])
        shimmer = np.std(amplitudes) / (np.mean(amplitudes) + 1e-8)
        
        return jitter, shimmer
    
    def preprocess_pipeline(self, filepath, extract_features=True):
        """Complete preprocessing pipeline"""
        # 1. Load audio
        audio = self.load_audio(filepath)
        
        # 2. Denoise with wavelet transform
        audio = self.wavelet_denoise(audio)
        
        # 3. Apply bandpass filter
        audio = self.apply_bandpass_filter(audio, *Config.BANDPASS_RANGE)
        
        # 4. Normalize
        audio = self.normalize(audio)
        
        if not extract_features:
            return audio
        
        # 5. Extract multimodal features
        mfcc = self.extract_mfcc(audio)
        mel_spec = self.extract_mel_spectrogram(audio)
        jitter, shimmer = self.extract_jitter_shimmer(audio)
        
        # 6. Create 2D time-frequency representation
        # Ensure same number of time frames
        min_time_frames = min(mfcc.shape[1], mel_spec.shape[1])
        mfcc = mfcc[:, :min_time_frames]
        mel_spec = mel_spec[:mfcc.shape[0], :min_time_frames]
        
        # Stack MFCC and Mel features as channels
        feature_map = np.stack([mfcc, mel_spec], axis=-1)
        
        return {
            'feature_map': feature_map,  # Shape: (freq_bins, time_frames, 2)
            'jitter': jitter,
            'shimmer': shimmer,
            'audio': audio
        }

# ============================================================================
# 3. CNN-BiLSTM MODEL ARCHITECTURE
# ============================================================================
class CNNBiLSTMModel:
    """Hybrid CNN-BiLSTM model with Mish activation"""
    
    @staticmethod
    def mish(x):
        """Mish activation function (Equation 4 from paper)"""
        return x * tf.math.tanh(tf.math.softplus(x))
    
    @staticmethod
    def build_model(input_shape, n_classes=Config.N_CLASSES):
        """
        Build the hybrid CNN-BiLSTM model
        Input shape: (time_frames, freq_bins, channels)
        """
        inputs = layers.Input(shape=input_shape)
        
        # =========== CNN for Spatial Feature Extraction ===========
        x = layers.Conv2D(32, (3, 3), padding='same', 
                         kernel_regularizer=regularizers.l2(0.001))(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation(CNNBiLSTMModel.mish)(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(Config.DROPOUT_RATE)(x)
        
        x = layers.Conv2D(64, (3, 3), padding='same',
                         kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation(CNNBiLSTMModel.mish)(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(Config.DROPOUT_RATE)(x)
        
        x = layers.Conv2D(128, (3, 3), padding='same',
                         kernel_regularizer=regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation(CNNBiLSTMModel.mish)(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(Config.DROPOUT_RATE)(x)
        
        # =========== Reshape for BiLSTM ===========
        # Convert from (batch, time, freq, channels) to (batch, time, features)
        x = layers.Reshape((-1, x.shape[2] * x.shape[3]))(x)
        
        # =========== BiLSTM for Temporal Modeling ===========
        x = layers.Bidirectional(
            layers.LSTM(Config.BILSTM_UNITS, return_sequences=True)
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(Config.DROPOUT_RATE)(x)
        
        # =========== Global Pooling and Dense Layers ===========
        x = layers.GlobalAveragePooling1D()(x)
        
        x = layers.Dense(Config.DENSE_UNITS, activation=CNNBiLSTMModel.mish)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(Config.DROPOUT_RATE)(x)
        
        # =========== Output Layer ===========
        outputs = layers.Dense(n_classes, activation='softmax')(x)
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs)
        
        return model
    
    @staticmethod
    def compile_model(model, learning_rate=Config.LEARNING_RATE):
        """Compile model with optimizer and metrics"""
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')
            ]
        )
        
        return model

# ============================================================================
# 4. TRAINING AND EVALUATION
# ============================================================================
class PDDetector:
    """Main class for Parkinson's Disease detection"""
    
    def __init__(self):
        self.preprocessor = AudioPreprocessor()
        self.model = None
        
    def create_callbacks(self, model_path='best_model.h5'):
        """Create training callbacks"""
        return [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=Config.PATIENCE,
                restore_best_weights=True
            ),
            callbacks.ModelCheckpoint(
                model_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            ),
            callbacks.CSVLogger('training_log.csv')
        ]
    
    def train(self, X_train, y_train, X_val, y_val, input_shape):
        """Train the model"""
        # Build model
        self.model = CNNBiLSTMModel.build_model(input_shape)
        self.model = CNNBiLSTMModel.compile_model(self.model)
        
        print("Model Summary:")
        self.model.summary()
        
        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            callbacks=self.create_callbacks(),
            verbose=1
        )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        metrics = ['loss', 'accuracy', 'precision', 'recall', 'auc']
        
        print("\n" + "="*50)
        print("TEST RESULTS")
        print("="*50)
        for metric, value in zip(metrics, results):
            print(f"{metric.upper():12}: {value:.4f}")
        
        return dict(zip(metrics, results))
    
    def predict(self, audio_file):
        """Make prediction on a single audio file"""
        # Preprocess
        features = self.preprocessor.preprocess_pipeline(audio_file)
        
        # Prepare input (add batch dimension)
        feature_map = features['feature_map']
        feature_map = np.transpose(feature_map, (1, 0, 2))  # (time, freq, channels)
        feature_map = np.expand_dims(feature_map, axis=0)
        
        # Predict
        predictions = self.model.predict(feature_map, verbose=0)[0]
        
        # Get top prediction
        pred_class_idx = np.argmax(predictions)
        pred_class = Config.CLASSES[pred_class_idx]
        confidence = predictions[pred_class_idx]
        
        return {
            'class': pred_class,
            'confidence': float(confidence),
            'all_predictions': predictions,
            'jitter': features['jitter'],
            'shimmer': features['shimmer']
        }

# ============================================================================
# 5. VISUALIZATION AND ANALYSIS
# ============================================================================
class Visualizer:
    """Visualization utilities"""
    
    @staticmethod
    def plot_spectrogram(audio, sample_rate=Config.SAMPLE_RATE, title="Spectrogram"):
        """Plot STFT spectrogram"""
        D = librosa.stft(audio)
        S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
        
        plt.figure(figsize=(12, 4))
        librosa.display.specshow(S_db, sr=sample_rate, 
                                x_axis='time', y_axis='log')
        plt.colorbar(format='%+2.0f dB')
        plt.title(title)
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_training_history(history):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes = axes.flatten()
        
        metrics = ['accuracy', 'loss', 'precision', 'recall']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            ax.plot(history.history[metric], label=f'Training {metric}')
            ax.plot(history.history[f'val_{metric}'], label=f'Validation {metric}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.capitalize())
            ax.set_title(f'Training and Validation {metric.capitalize()}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, classes=Config.CLASSES):
        """Plot confusion matrix"""
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=classes, yticklabels=classes)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        return plt.gcf()

# ============================================================================
# 6. DEMONSTRATION AND USAGE
# ============================================================================
def demonstrate_with_sample_data():
    """Demonstrate the complete pipeline with synthetic data"""
    print("="*60)
    print("PARKINSON'S DISEASE DETECTION RESULTS")
    print("="*60)
    
    # Create synthetic data for demonstration
    np.random.seed(42)
    n_samples = 100
    time_frames = 128
    freq_bins = Config.N_MFCC
    channels = 2  # MFCC + Mel
    
    # Generate synthetic features
    X_demo = np.random.randn(n_samples, time_frames, freq_bins, channels).astype(np.float32)
    y_demo = np.random.randint(0, Config.N_CLASSES, n_samples)
    y_demo_onehot = tf.keras.utils.to_categorical(y_demo, Config.N_CLASSES)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_demo, y_demo_onehot, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42
    )
    
    print(f"\nData shapes:")
    print(f"Train: {X_train.shape}, {y_train.shape}")
    print(f"Val:   {X_val.shape}, {y_val.shape}")
    print(f"Test:  {X_test.shape}, {y_test.shape}")
    
    # Initialize detector
    detector = PDDetector()
    
    # Train (with reduced epochs for demo)
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    history = detector.train(X_train, y_train, X_val, y_val, X_train.shape[1:])
    
    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    
    results = detector.evaluate(X_test, y_test)
    
    # Demonstrate preprocessing on a synthetic audio file
    print("\n" + "="*60)
    print("PREPROCESSING")
    print("="*60)
    
    # Create a synthetic audio signal for demonstration
    duration = 3.0
    t = np.linspace(0, duration, int(duration * Config.SAMPLE_RATE))
    synthetic_audio = 0.5 * np.sin(2 * np.pi * 200 * t)  # 200 Hz tone
    synthetic_audio += 0.2 * np.random.randn(len(t))     # Add noise
    
    # Save to temporary file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        import soundfile as sf
        sf.write(tmp.name, synthetic_audio, Config.SAMPLE_RATE)
        
        # Preprocess
        preprocessor = AudioPreprocessor()
        features = preprocessor.preprocess_pipeline(tmp.name)
        
        print(f"\nExtracted features:")
        print(f"  Feature map shape: {features['feature_map'].shape}")
        print(f"  Jitter: {features['jitter']:.4f}")
        print(f"  Shimmer: {features['shimmer']:.4f}")
    
    print("\n" + "="*60)
    print("COMPLETE")
    print("="*60)
    print("\n")
    print("")
    
    return detector, results

# ============================================================================
# 7. MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    try:
        detector, results = demonstrate_with_sample_data()
        
        print("\n" + "="*60)
        print("KEY METRICS FROM PAPER (FOR COMPARISON)")
        print("="*60)
        print("Reported in paper:")
        print(f"  Accuracy:    94.2%")
        print(f"  F1-Score:    0.935")
        print(f"  Sensitivity: 92.6%")
        print(f"  Specificity: 95.3%")
        print(f"  ROC-AUC:     0.97")
        
        
    except Exception as e:
        print(f"Error during demonstration: {e}")
        print("\nMake sure all dependencies are installed:")
        print("pip install numpy librosa tensorflow scipy pywt matplotlib seaborn")

