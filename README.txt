IceDreamer and DPSI reproducibility archive
==========================================
Paper: DPSI and IceDreamer: Process-Guided Multimodal Representation for Seasonal Arctic Sea-Ice Forecasting

1. Contents
 data/: DPSI monthly cards, measured antecedents, six activation rules, geographic arrays,
 training-fitted text projection, frozen DeepSeek card features and numerical-card controls.
 Model/: forecasting implementation. Public model.py provides the uniform-conditioning model.
 checkpoints/: seed42 forecasting weights. examples/: one actual four-month test packet.
 results/: recorded evaluation tables and source provenance.
 native/: original selective-scan extension source.

2. Forecasting
 Install PyTorch and CUDA, then the dependencies listed in environment.txt.
 Install the native scan kernel with: pip install ./native/selective_scan
 The tested binary is included in native/prebuilt; its runtime fingerprint is recorded there.
 Run: python predict.py --input examples/input.npz --output forecast.npz
 The input packet contains x[41,448,304] and history_indices[12]. Output SIC has shape[4,448,304].
 Cached card encoding permits inference without downloading or running the language encoder.

3. Data and protocols
 SIC: NOAA/NSIDC Sea Ice Concentration Climate Data Record, version4.
 Atmospheric variables: ERA5. Ocean variables: ORAS5.
 The fixed split uses1979--2010 training,2011--2014 validation and2015--2022 test partitions.
 Windows are constructed separately:369/33/81 origins; actual test target windows begin2016.
 TableI and data/time_dict.json give numerical histories. DPSI supplies12-month regional histories.
 All displayed fitted-run comparisons use seed42. MAE/RMSE use SIC percentage points;
 ACC uses the task's training-reference anomaly definition; IIEE uses625km2 nominal grid cells.
 Annual September evaluation has20 independent fits for2001--2020, each trained throughY-5,
 selected usingY-4 throughY-1, with a9999-cell September mask for RMSE.

4. Source lineage
 Forecast layers use the visual state-space and Dream implementations recorded in ORIGINS.json.
 The release copy removes unused prompt-cache IO at model initialization; learned tensor keys
 and initial tensors are checked against the experiment implementation. No earlier training
 file or checkpoint is changed. Inference replay is checked on the actual example packet.

5. Reuse and citations
 Cite this study and the original observation products when using DPSI.
 Native scan code and incorporated dependencies retain their original copyright notices.
 THIRD_PARTY_NOTICES.txt identifies upstream implementations. This archive provides the
 materials prepared for author release; repository identifiers can be assigned on deposit.

6. Train from source observations
 Prepare normalized arrays with:
 python prepare_numerical.py --source /path/to/data_preprocess --sic /path/to/SIC.npy --land /path/to/land.npy --output /path/to/numerical
 Train the predictor with:
 python train.py --data /path/to/numerical --output /path/to/run --seed 42
 Train a response correction with:
 python response_train.py --data /path/to/numerical --output /path/to/response --objective joint
 Other objectives: forecast, observation, consistency. Cached equivalent-text views and
 historical thermal targets are included in data/. The reproduction/ folder retains
 the construction and study scripts from the original project for source traceability.

 Use --representation numeric with train.py for the matched numerical-card control.
