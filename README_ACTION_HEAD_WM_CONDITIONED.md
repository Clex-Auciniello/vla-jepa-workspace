# VLA-JEPA — Stage 2: Frozen World Model → Future Latents → Action Head

**Esperimento distinto** da `joint_training`, `wm_mixture_training`, `action_head` (E1–E4) e `action_head_embedding`. Il nuovo package NON modifica alcuno di questi package e NON modifica `external/lerobot`, le dipendenze Conda o il controller ROS.

## 1. Ipotesi e configurazione architetturale

L'ipotesi sperimentale è che lo **stato futuro latente** predetto dal World Model già addestrato sulla mixture fornisca una fonte di condizionamento aggiuntiva utile alla generazione delle azioni. Il **training del secondo stadio utilizza esclusivamente** `/mnt/beegfs/a.cuciniello9/datasets/robotic/vla_jepa_offline_merged`.

Per ogni timestep robotico `t` di una traiettoria:

1. **Qwen3-VL** (congelato) elabora due immagini **correnti** (front + gripper) e il testo del task, esattamente come nella baseline.
2. Un hook sul modulo input embeddings di Qwen sostituisce funzionalmente le **32 occorrenze** di `<|embodied_action|>` con lo **stesso vettore `nn.Parameter` BF16**. I layer Qwen sono congelati, ma il backward può attraversarli verso il parametro.
3. Dallo **stesso forward Qwen** si estraggono i 32 `z_embodiment` `[B,32,2048]` e i latent `action_tokens` di Qwen. Si selezionano i **primi 8 action token** per il passaggio predittivo immediato.
4. **V-JEPA2 congelato** codifica i due frame *osservati* `(t-1,t)` per ciascuna delle due camere. Al timestep iniziale: `(0,0)`, senza leggere un frame futuro. La feature `S0` ha shape `[B,256,2048]` (due viste unite lungo le feature).
5. **World Predictor congelato**, con gli stessi pesi del WM-only pretraining, usa `(S0, z_action[:,:8])` per produrre **una sola previsione** `S1_hat` `[B,256,2048]`.
6. Il condizionamento è la **concatenazione diretta**: `C = cat([z_embodiment, S1_hat], dim=1)` → **`[B,288,2048]`**. Nessuna nuova proiezione, pooling, MLP, Q-Former o gate.
7. L'**Action Head DiT originale** riceve questi 288 token come `conditioning_tokens`. Il suo forward di Flow Matching, con `repeated_diffusion_steps=8`, rimane quello di LeRobot: chunk da **7 azioni 7D** e valid mask per il padding finale.

La cross-attention già presente nella DiT impara a selezionare fra token Qwen e predizione WM. **Sono addestrati soltanto DiT + un unico embedding BF16 sostitutivo**; nessun gradiente aggiorna Qwen, V-JEPA2 o World Predictor. In particolare `z_action` è *detach* e V-JEPA2 / Predictor sono eseguiti sotto `torch.no_grad()`.

Questa **non** è una predizione autoregressiva multi-step, e **non** usa `(S0,S1,S2)` o frame futuri realmente osservati. Si utilizza solo la previsione del prossimo tubelet temporale corrispondente ai due frame successivi. Il numero di token futuri non deve eguagliare il chunk di 7 azioni.

### Input dei campioni

| Stream | Elementi | Dati |
|---|---|---|
| Qwen | `I_front[t]`, `I_gripper[t]`, testo | Identico a E1–E4 |
| V-JEPA2 | `I_front[t-1:t+1]`, `I_gripper[t-1:t+1]` | **Solo passato e presente**, 2 frame per camera |
| DiT target | `actions[t:t+7]` | Solito chunk 7D, padding mask invariata |
| Split | 1 TFRecord + 1 scripted per task in validation | Stesso manifest E1–E4 |

Il **WM-only mixture** è usato soltanto come sorgente dei **pesi preaddestrati**, **mai** come sorgente dati del secondo stadio.

## 2. Epoche *reali*, uguali alla baseline Action Head

Il dataset e il sampler derivano da `action_head.dataset.ActionDataset` **senza modificarlo**. Ogni *epoca reale* percorre **una volta ogni timestep originale** dei 12 task in distribution (01,02,03,04,06,07,08,09,11,12,13,14). Come nella baseline, i task con meno frame ripetono frame casuali per raggiungere la lunghezza del task più lungo. Ciò garantisce **un campione per task in ogni riga da 12** e conserva il bilanciamento E1–E4: non è un'epoca virtuale, né un sottocampionamento arbitrario, né un cambio di dataset.

- `4 GPU × 3 campioni = 12` per microbatch globale;
- `grad_accum=2`: **24 osservazioni** per optimizer step (2 per task), tranne l'ultimo quando il task più lungo ha un numero dispari di frame;
- `steps_per_epoch = ceil(max_frame_task / 2)`;
- seed `1000` identico su tutte le GPU e `epoch_indices(seed, epoch)` invariato;
- validazione **senza oversampling** su tutte le 24 traiettorie del manifest, calcolando sia macro-average sui 12 task sia media pesata per frame;
- statistiche `ACTION=MIN_MAX` dal solo train, `VISUAL=IDENTITY`; nessun clip/snap/binarizzazione del gripper;
- originale ultimo timestep nullo **valido**; maschera solo sul padding aggiunto dopo la fine delle traiettorie.

Il training mantiene `epochs: 30`, lo scheduler warmup+cosine e i due gruppi AdamW della baseline `action_head_embedding` (DiT LR 1e-4, embedding BF16 LR 1e-3; dettagli nello YAML). Nessuna re-inizializzazione della DiT.

### Checkpoint *dentro* un'epoca reale

Il calcolo WM + V-JEPA + backward Qwen è più costoso della baseline: un'epoca può durare oltre il limite SLURM di 7 ore. Per **non perdere un'intera epoca vera**, il trainer salva in aggiunta **ogni 500 optimizer step** e dopo 410 minuti di esecuzione. Non cambia il sampler e **non crea alcuna epoca artificiale**: il checkpoint conserva `next_epoch`, `step_in_epoch`, optimizer, scheduler, RNG separato per ciascuna GPU e `local_epoch_loss_sum` per proseguire la stessa epoca e ricostruire correttamente la sua media.

Il checkpoint viene sempre salvato a fine epoca **prima** della validation completa. Se il job termina prima della validation, essa rimane esplicitamente `validation_pending` e viene eseguita all'avvio del job successivo, prima di riprendere un'epoca. In condizioni normali la validation viene eseguita **a ogni epoca reale**.

Le soglie sui piccoli gradienti o sulla percentuale di componenti BF16 aggiornate **NON esistono nel normale training**. Il codice li misura e stampa **soltanto durante lo smoke test**.

## 3. File del package, dipendenze già esistenti

```text
src/action_head_wm_conditioned/
  __init__.py
  dataset.py              # Solo recupero t-1 e video [B,2,2,3,224,224]
  policy.py               # Qwen hook BF16, V-JEPA2 S0, predictor S1, concat, loss
  trainer.py              # Real-epoch DDP/validazione/optimizer/checkpoint/resume
  train.py                # Entrypoint preflight/stats/smoke/verify/train
  configs/action_head_wm_conditioned.yaml
  tests/__init__.py
  tests/test_wm_conditioning.py
slurm/action_head_wm_conditioned.sbatch
README_ACTION_HEAD_WM_CONDITIONED.md
```

Il package **importa direttamente** questi moduli già presenti nel workspace:

- `src/action_head/dataset.py`: `ActionDataset`, `collate`, `prepara_dati` e sampler E1–E4;
- `src/action_head/processors.py`: `crea_processors`, `esporta` (include `policy_postprocessor_ur5e.json`);
- `src/action_head_embedding/policy.py`: hook BF16 e risoluzione checkpoint;
- `src/vla_jepa_offline`: `TRAIN_TASKS`, parser PKL, `_rgb_to_tensor`, `init_distributed`, `_rng_state`, `_restore_rng`;
- LeRobot VLA-JEPA installato nell'attuale ambiente (`modeling_vla_jepa.py`, `world_model.py`, `qwen_interface.py`).

**Non reinstallare LeRobot e non duplicare il submodule.** `src/action_head/`, `src/action_head_embedding/`, `src/vla_jepa_offline/` devono esistere già sul cluster. L'estrazione ZIP **non** li sovrascrive.

## 4. Percorsi

Nel file YAML:

```yaml
pretrained_path: /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace/checkpoints/wm_mixture_training/wm_only/checkpoint_A
output_root: /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace/checkpoints/action_head_wm_conditioned
dataset_root: /mnt/beegfs/a.cuciniello9/datasets/robotic/vla_jepa_offline_merged
split_manifest: /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace/checkpoints/action_head/shared_split_1plus1.json
```

Il loader interpreta `checkpoint_A` come slot del WM-only e carica `checkpoint_A/pretrained_model/`. **Prima del nuovo training controllare che lo slot scelto rappresenti davvero il WM-only preaddestrato definitivo:** gli slot A/B vengono sovrascritti dal job precedente. Meglio usare uno snapshot stabile e aggiornare il valore `pretrained_path` *prima* del primo avvio, mantenendolo costante nei successivi resume.

## 5. Installazione e comandi sul cluster

Dalla radice del workspace:

```bash
cd /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace
unzip -o /percorso/vla_jepa_action_head_wm_conditioned.zip -d .
mkdir -p logs

module load anaconda/3
eval "$(conda shell.bash hook)"
conda activate vla_jepa_ddp

TRAINING_ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training
export PYTHONPATH="$PWD/src:$PWD:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"

# Controllo CPU: sorgente WM-only completa
python -m action_head_wm_conditioned.train \
  --config src/action_head_wm_conditioned/configs/action_head_wm_conditioned.yaml \
  --preflight-checkpoint

# Controllo CPU: soli dati robotici merged, statistiche, epoche reali
python -m action_head_wm_conditioned.train \
  --config src/action_head_wm_conditioned/configs/action_head_wm_conditioned.yaml \
  --stats-only

# Unit tests CPU (senza Qwen/V-JEPA2 reali)
python -m unittest discover -s src/action_head_wm_conditioned/tests -v

# Smoke: 4 GPU, 1 step + poche validation batch; output isolato /smoke
sbatch --export=ALL,MODE=smoke slurm/action_head_wm_conditioned.sbatch

# Dopo lo smoke: verifica il resume, i pesi export e la predizione
sbatch --export=ALL,MODE=verify slurm/action_head_wm_conditioned.sbatch

# Training vero, 4 GPU, 7 ore SLURM (auto-stop a 410 min)
sbatch slurm/action_head_wm_conditioned.sbatch

# Identico comando per il resume del training dallo slot A/B più recente
sbatch slurm/action_head_wm_conditioned.sbatch
```

Lo SLURM è costruito sullo stesso account/QoS/partition/esclusioni/Conda del package `action_head_embedding`: quattro GPU, 16 CPU, `--exclusive`, sette ore. Creare `logs/` **prima** di eseguire `sbatch`.

## 6. Checkpoint, formato e controller

```text
checkpoints/action_head_wm_conditioned/
  checkpoint_A/
    pretrained_model/
      config.json
      model.safetensors         # Qwen + V-JEPA2 + Predictor + DiT standard
      policy_preprocessor.json
      policy_postprocessor.json
      policy_postprocessor_ur5e.json
      ...
    metadata.json              # progress reale, validation_pending, fingerprint
    trainer_state.pt           # optimizer/scheduler/RNG/progress + BF16 Param
  checkpoint_B/
  metrics.jsonl
  smoke/                       # soltanto test
```

Al salvataggio il vettore sostitutivo BF16 viene copiato nella singola riga originale di Qwen; **il parametro aggiuntivo non entra nel `model.safetensors`**. L'optimizer mantiene il suo stato (e il vettore BF16 separato) in `trainer_state.pt`. Qwen, Video Encoder e World Predictor restano disponibili nei pesi esportati.

**ATTENZIONE: questo checkpoint NON implementa ancora il nuovo forward del controller.** Il modello LeRobot standard conserva `VLAJEPAModel.predict_action()`, che usa soltanto `z_embodiment`. Durante questo training il nuovo forward predittivo è nel wrapper `WMPredictiveFlowMatchingLoss`. Nella fase successiva occorrerà portare nel controller **esattamente**: buffer di 2 frame osservati per camera (stessa cadenza del dataset), estrazione `S0`, Qwen `z_action[:,:8]`, predizione `S1_hat`, concatenazione e chiamata della DiT. Il controller *non* deve aggiungere un parametro trainable: la riga BF16 sarà già incorporata nel checkpoint.

## 7. Verifiche, limiti e assunzioni

- L'implementazione V-JEPA2/World Predictor del venv deve coincidere con i file `modeling_vla_jepa.py`, `world_model.py` e `qwen_interface.py` già utilizzati dal WM-only. Il codice sfrutta i metodi originali `_encode_qwen`, `_merge_views`, `video_encoder.get_vision_features`, `video_predictor` e `_action_loss`; non applica un secondo training WM né una loss WM.
- Il contesto di due frame di V-JEPA2 coincide con il primo prefisso causale che il WM-only utilizza nel pretraining (`causal_world_model_context=True`). Non si ricostruisce una finestra da otto frame includendo target futuri.
- **Nota sull'allineamento temporale di Qwen**: nel pretraining WM-only, Qwen vede l'immagine all'inizio della finestra di otto frame, mentre `S0` è calcolato sui primi due frame della finestra. Qui, per mantenere identica alla baseline la policy condizionata sul **frame corrente t**, Qwen vede `t`, e `S0` è derivato dalla coppia osservata `(t-1,t)`. È una piccola differenza di allineamento temporale rispetto al pretraining, non un errore di shape. Abbiamo scelto intenzionalmente di non introdurre un secondo forward Qwen o immagini future; va considerata nell'interpretazione dei risultati e, se necessario, valutata con un'ablazione separata.
- La stessa coppia `(t-1,t)` appartiene sempre alla stessa traiettoria. Per `t=0` si ripete il primo frame, per avere un input completo senza eliminare osservazioni.
- La frequenza temporale dei due frame deve essere la stessa durante training e inferenza reale: se il dataset è a 10Hz, il controller deve recuperare due frame consecutivi a quel ritmo, **non** due frame separati da un intero chunk da 7 azioni.
- I token Qwen e WM hanno entrambi 2048 dimensioni, ma non necessariamente condividono lo stesso spazio semantico. Qui scegliamo intenzionalmente la **concatenazione diretta**, delegando l'allineamento alla cross-attention DiT durante il secondo stadio.
- La memoria GPU e la compatibilità esatta con il checkpoint WM-only reale sono verificabili **solo** sul cluster: in questo ambiente sono disponibili codice sorgente e test CPU, non il checkpoint da miliardi di parametri o GPU A100 per lo smoke DDP. **Non dichiarare il training validato sul cluster prima di eseguire lo smoke.**
- Se un job dovesse esaurire la VRAM, è una limitazione del budget di memoria (Qwen backward + V-JEPA2 + World Predictor + contesto 288 token), non un motivo per cambiare automaticamente il dataset o creare epoche virtuali. Eventuali cambi di batch/accumulation dovrebbero essere espliciti e testati.
