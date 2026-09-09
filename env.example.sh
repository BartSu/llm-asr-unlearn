# Paths to the corpora manifests and the released checkpoints.
#
#   cp env.example.sh env.sh && $EDITOR env.sh && source env.sh
#
# Everything under tagspeech/ reads these two variables instead of hard-coded
# paths: the hydra configs resolve them through ${oc.env:...}, the data configs
# through os.path.expandvars (see tagspeech/data_module.py::load_data_config),
# and the run scripts fail immediately if either is unset. env.sh is gitignored.

# Lhotse manifests, one directory per corpus. Build them with the lhotse recipes
# (see tagspeech/configs/*/data_configs/*.yaml for the exact file names):
#
#   $TAGSPEECH_DATA/ami/manifests/ami-sdm_{train,dev,test}_multiASR.jsonl.gz
#   $TAGSPEECH_DATA/alimeeting/manifests/alimeeting-ch0_{train,eval,test}_multiASR.jsonl.gz
export TAGSPEECH_DATA=/path/to/manifests

# Released TagSpeech checkpoints plus the enrollment banks built by
# tagspeech/scripts/build_enroll_bank.py:
#
#   $TAGSPEECH_MODELS/TagSpeech-AMI/{audio_encoder,voice_encoder,projectors.pt,digit_embeddings.pt}
#   $TAGSPEECH_MODELS/TagSpeech-AMI-llm/                     (Qwen2.5-7B-Instruct, frozen)
#   $TAGSPEECH_MODELS/TagSpeech-Alimeeting{,-llm}/
#   $TAGSPEECH_MODELS/enroll_bank_{ami,ali}_{train,test}.pt
#
# The two base models come from HuggingFace:
#   huggingface-cli download AudenAI/TagSpeech-AMI         --local-dir $TAGSPEECH_MODELS/TagSpeech-AMI
#   huggingface-cli download AudenAI/TagSpeech-Alimeeting  --local-dir $TAGSPEECH_MODELS/TagSpeech-Alimeeting
export TAGSPEECH_MODELS=/path/to/models
