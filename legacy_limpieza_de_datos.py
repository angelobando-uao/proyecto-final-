import os
import zipfile
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 1. EXTRACCIÓN Y LIMPIEZA INICIAL
with zipfile.ZipFile('digital_marketing_campaign_dataset.csv.zip', 'r') as z:
    z.extractall('.')

df = pd.read_csv('digital_marketing_campaign_dataset.csv')

# Eliminar duplicados y columnas de ruido/identificadores no predictivos
df = df.drop_duplicates().drop(columns=['CustomerID', 'AdvertisingPlatform', 'AdvertisingTool'], errors='ignore')

# Definir variable objetivo (ej. 'Conversion') y características
TARGET = 'Conversion'
X = df.drop(columns=[TARGET])
y = df[TARGET].values

# Separación estratificada (80% entrenamiento, 20% validación)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. PIPELINE DE PREPROCESAMIENTO AUTOMÁTICO
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), num_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cat_cols)
])

# Ajustar y transformar los conjuntos
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)

# 3. ARQUITECTURA DEEP LEARNING (MLP)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_proc.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation='sigmoid') # Salida probabilística [0, 1]
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# Detención temprana para evitar sobreajuste
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=8, mode='max', restore_best_weights=True)

# 4. ENTRENAMIENTO Y EVALUACIÓN
model.fit(
    X_train_proc, y_train,
    validation_data=(X_test_proc, y_test),
    epochs=50,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

loss, acc, auc = model.evaluate(X_test_proc, y_test, verbose=0)
print(f"\nMétricas en Test -> Accuracy: {acc:.4f} | AUC-ROC: {auc:.4f}")

# 5. EXPORTACIÓN PARA PRODUCCIÓN
os.makedirs('marketing_ai_bundle', exist_ok=True)
joblib.dump(preprocessor, 'marketing_ai_bundle/preprocessor.joblib')
model.save('marketing_ai_bundle/marketing_dl_model.keras')
print("Artefactos exportados en '/marketing_ai_bundle/' listos para despliegue.")