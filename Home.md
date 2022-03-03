# PatientTM - Patient Trajectory Modelling
PatientTM is a solution for modelling patient trajectories according to different clinical outcomes (e.g. readmission prediction, diagnoses prediction) using multimodal clinical information, which includes textual information from clinical notes (we only use discharge notes), timing data, and coding information from standard vocabularies for the representation of patient admissions and trajectories.

PatientTM can operate at two different levels, performing predictions at the individual admission level or at a sequence-based level where multiple admissions are considered through a sliding window mechanism. As of now, PatientTM supports the prediction of two different clinical outcomes: early patient readmission (30 days), and next visit diagnoses prediction.

# Running the system
Example commands for running PatientTM in the different possible configurations are provided below. PLEASE ensure that you run the code from the `cbert_precomputed_10stratified_folds_multitask` branch as it contains the most recent and developed version of PatientTM.

Important notes to consider when configuring the desired python command:
* PatientTM supports different input features, which can be used either separately or combined in feature sets. Input features to be used must be provided in the Python command using the `-feat` argument. Please provide one or more features from the following list: `clinical_text`, `daystoprevadmit`, `duration`, `diag_ccs`, `proc_ccs`, `small_diag_icd9`, `small_proc_icd9`, `cui`.

* PatientTM supports the prediction of diagnoses codes using two different standard vocabularies: a simplified version of ICD9, and CCS. To select the type of vocabulary to be used, provide the `--codes_to_predict` argument with one the following parameters: `small_diag_icd9`, `diag_ccs`.

* Subsampling is only provided as an option in readmission prediction (through the `--subsampling` flag), where positive and negative samples are randomly drawn from folds in a balanced strategy.

* Admission/Sequence level prediction is configured through the `--task_name` input argument. For readmission prediction on the admission level use `readmission`, for diagnosis prediction on the admission level use `diagnosis_prediction`, and for sequence level prediction use `trajectory_modelling`.

    * When using the `trajectory_modelling` option, further distinction is provided through the `trajectory_subtask_name` argument where on the following must be selected: `readmission`, `diagnosis`.

    * Finally, if `diagnosis` is selected in `trajectory_subtask_name`, the user must provide the desired type of code to predict through `--codes_to_predict`: `small_diag_icd9 `, `diag_ccs`.

## Admission-level prediction
### Early readmission (30 days)

    $ CUDA_VISIBLE_DEVICES=0 python3 ./main.py   --task_name readmission   --readmission_mode discharge   --do_train   --data_dir /PatientTM/data/extended_folds/discharge_subjectsplit/   --bert_model /PatientTM/model/pretraining   --max_seq_length 512   --output_dir /PatientTM/results/result_discharge --early_stop --train_batch_size 64 --num_train_epochs 30 --learning_rate 0.001 --subsampling -feat daystoprevadmit duration clinical_text

### Next visit diagnoses

    $ CUDA_VISIBLE_DEVICES=0 python3 ./main.py   --task_name diagnosis_prediction   --readmission_mode discharge   --do_train   --data_dir /PatientTM/data/extended_folds/discharge_subjectsplit/  --bert_model /PatientTM/model/pretraining   --max_seq_length 512   --output_dir /PatientTM/results/result_discharge --early_stop  --train_batch_size 64 --num_train_epochs 30 --learning_rate 0.001 --codes_to_predict small_diag_icd9 -feat clinical_text small_diag_icd9

## Sequence-level prediction

sliding window
network parameters
here we used precomputed representations
readmission/diagnosis distinction with a different flag. Codes to predict further divided with another flag

### Early readmission (30 days)

    $ CUDA_VISIBLE_DEVICES=0 python3 ./main.py   --task_name trajectory_modelling --trajectory_subtask_name readmission  --readmission_mode discharge   --do_train   --data_dir /clinicalBERT/data/extended_folds/discharge_subjectsplit_trajectory/ --output_dir /clinicalBERT/results/result_discharge  --train_batch_size 64 --num_train_epochs 200 --learning_rate 0.1 --recurrent_num_layers 2 --recurrent_hidden_size 100 --recurrent_network LSTM --bidirectional --visit_sliding_window 3

### Next visit diagnoses

    $ CUDA_VISIBLE_DEVICES=0 python3 ./main.py   --task_name trajectory_modelling --trajectory_subtask_name diagnosis --codes_to_predict small_diag_icd9  --readmission_mode discharge   --do_train   --data_dir /clinicalBERT/data/extended_folds/discharge_subjectsplit_trajectory/ --output_dir /clinicalBERT/results/result_discharge  --train_batch_size 64 --num_train_epochs 200 --learning_rate 0.1 --recurrent_num_layers 2 --recurrent_hidden_size 100 --recurrent_network LSTM --bidirectional --visit_sliding_window 3
