# 🎵 SoundSpace --- Music Recommendation & Clustering System

SoundSpace is a machine learning project that explores music similarity
through audio analysis, unsupervised clustering, and content-based
recommendations. It extracts numerical features from music tracks,
reduces their dimensionality, investigates clusters, and recommends
similar tracks using a nearest-neighbors model.

## Project highlights

-   Audio feature extraction with Librosa
-   Exploratory data analysis and preprocessing
-   Feature scaling with `StandardScaler`
-   Dimensionality reduction with PCA
-   Clustering experiments with K-Means, DBSCAN, and Agglomerative
    Clustering
-   Content-based recommendations using K-Nearest Neighbors and cosine
    distance
-   Hybrid reranking using audio similarity and genre matching

## Dataset

The project uses the **FMA Small (Free Music Archive)** dataset. A
subset of 3,000 tracks was processed for the current experiments.

Original audio files and compressed dataset archives are not included in
this repository. Obtain the dataset from its official source and place
it in the local data directory expected by the notebooks.

## Audio feature extraction

Audio was loaded as mono at a sampling rate of 22,050 Hz. The pipeline
produces 49 numerical features across 15 feature groups:

  Feature group        Description
  -------------------- -------------------------------------------------
  Zero Crossing Rate   How frequently the waveform changes sign
  RMS Energy           Signal energy
  Spectral Centroid    Spectral brightness
  Tempo                Estimated musical tempo
  MFCC                 Timbral characteristics
  Chroma               Pitch-class distribution
  Tonnetz              Harmonic relationships
  Spectral Bandwidth   Spread of spectral energy
  Spectral Rolloff     Frequency below which most spectral energy lies
  Spectral Contrast    Difference between spectral peaks and valleys
  Spectral Flatness    How noise-like or tonal a signal is
  Spectral Flux        Change in spectrum over time
  Onset Strength       Strength of musical onsets
  Harmonic Energy      Harmonic component energy
  Percussive Energy    Percussive component energy

## Machine learning workflow

### 1. Preprocessing

Numerical audio features are separated from track identifiers and
metadata. The data is checked for missing values and duplicates, then
standardized using `StandardScaler`.

### 2. Dimensionality reduction

PCA reduces the 49-dimensional feature space to 30 principal components,
targeting approximately 95% explained variance in the current
experiment.

### 3. Clustering

Three unsupervised approaches are explored:

-   **K-Means:** tested across multiple values of K and assessed using
    inertia and silhouette score.
-   **DBSCAN:** tested with different epsilon values to investigate
    density-based groups and noise points. An `eps` value of 5.0 was
    used in one experiment.
-   **Agglomerative Clustering:** hierarchical clustering explored with
    Ward linkage and two clusters.

These are exploratory experiments; cluster labels should not be
interpreted as definitive music genres.

## Recommendation engine

The content-based recommendation model uses `NearestNeighbors` with
cosine distance on PCA-transformed audio feature vectors.

Given a track ID, the system: 1. Finds the track in the processed
catalogue. 2. Retrieves its feature representation. 3. Finds the nearest
tracks by cosine distance. 4. Excludes the input track from the
recommendations. 5. Returns recommended track metadata and a similarity
score.

The current model recommends tracks represented in the prepared
catalogue; it does not automatically process arbitrary new audio files.

### Hybrid reranking experiment

A hybrid score combines audio similarity with genre matching:

``` python
hybrid_score = (1 - genre_weight) * audio_similarity + genre_weight * genre_match
```

In the recorded experiment, Genre Match@5 was 39.2% for the baseline and
93.4% after hybrid reranking, with Hybrid Diversity@5 of 24.8%.

**Evaluation caveat:** genre information is used directly in hybrid
reranking. Therefore, the increase in Genre Match@5 demonstrates
stronger genre alignment by design; it is not independent evidence of
user satisfaction or listening preference.

## Repository structure

The exact files may evolve as the project is organized. The project
includes these main areas:

``` text
SoundSpace/
├── data/
│   ├── raw/                 # Local source data; not committed
│   ├── features/            # Extracted audio features
│   └── processed/           # Cleaned and merged datasets
├── models/                  # Serialized preprocessing and ML models
├── notebooks/               # Exploration and feature extraction
├── src/
│   ├── clustering/
│   ├── feature_extraction/
│   ├── preprocessing/
│   └── recommendation/
├── reports/
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR-USERNAME/SoundSpace.git
cd SoundSpace
```

### 2. Create and activate a virtual environment

**Windows**

``` bash
python -m venv .venv
.venv\\Scripts\\activate
```

**Linux / macOS / WSL**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the FMA metadata and audio files in the local directory expected
by the notebooks and scripts. Raw audio and dataset archives are
intentionally excluded from Git.

### 5. Run the notebooks

Open the notebooks in `notebooks/` and run the workflow in order. Ensure
the required data files and serialized model artifacts are present.

### 6. Run the application

If the Streamlit application is located at `src/recommendation/app.py`,
run:

``` bash
streamlit run src/recommendation/app.py
```

If `app.py` is elsewhere, adjust the command to match its actual path.

## Models and generated files

The `models/` directory may contain serialized artifacts such as the
scaler, PCA transformation, clustering model, and nearest-neighbors
recommendation model.

Only commit artifacts that are reasonably sized and that you are
permitted to redistribute. Do not commit raw audio archives, large
datasets, credentials, `.env` files, or personal access tokens. For
large model files, consider Git LFS or an external artifact host.

## Limitations and future work

-   Recommendations are limited to tracks in the processed catalogue.
-   Clustering results depend on feature selection, scaling,
    dimensionality reduction, and algorithm parameters.
-   Genre-based evaluation is not a substitute for human preference
    testing.
-   Future work can add user feedback, playlist generation,
    collaborative filtering, richer audio embeddings, and
    listening-based evaluation.

## Technologies

-   Python
-   Pandas and NumPy
-   Librosa
-   Scikit-learn
-   Matplotlib and Seaborn
-   Joblib
-   Jupyter Notebook
-   Streamlit

## Author

**YOUR NAME**\
B.Tech --- Computer Science and Engineering

------------------------------------------------------------------------

If you find this project interesting, feel free to star the repository.
