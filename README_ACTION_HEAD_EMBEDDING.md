# VLA-JEPA — secondo stadio WM-only → Action Head + embodiment BF16

Questo pacchetto implementa **la soluzione B**: un unico vettore BF16 addestrabile, inizializzato con la riga di Qwen corrispondente a `<|embodied_action|>`, sostituisce temporaneamente l'embedding delle sue **32 occorrenze** durante il forward. La Flow Matching Loss aggiorna la DiT e questo vettore, attraversando i layer Qwen **congelati**. I moduli Qwen, V-JEPA2 e World Predictor non ricevono update.

**Nessuna modifica a `external/lerobot`, all'installazione nel venv, al controller, al training congiunto o agli esperimenti E1–E4.** I diagnostici sui gradienti e sulla precisione BF16 sono abilitati **solo nello smoke test**. Nessun blocco per update piccoli/nulli nel training vero.

## Struttura e riuso

Installare facendo l'estrazione dello ZIP dalla **radice di `vla-jepa-workspace`**. Il pacchetto crea soltanto:

```text
src/action_head_embedding/
  __init__.py
  policy.py                     # nuovo parametro BF16 + hook temporaneo
  trainer.py                    # DDP, optimizer, checkpoint A/B e resume
  train.py                      # entrypoint
  configs/action_head_embedding.yaml
  tests/__init__.py
  tests/test_embedding.py       # unit test CPU con Qwen fittizio
slurm/action_head_embedding.sbatch
README_ACTION_HEAD_EMBEDDING.md
```

Il nuovo package **importa le implementazioni già presenti**:

- `src/action_head/dataset.py`: `ActionDataset`, `collate`, split 1 TFRecord + 1 scripted per task, statistiche MIN_MAX, sampler bilanciato;
- `src/action_head/processors.py`: `crea_processors`, `esporta` (incluso `policy_postprocessor_ur5e.json`);
- `src/vla_jepa_offline`: distribuzione, `_rng_state`, `_restore_rng` e costanti dei task;
- LeRobot/VLA-JEPA installato e utilizzato dagli altri job.

Le dipendenze e il dataset sono esattamente quelli dell'Action Head E1–E4; questo ZIP **non è un duplicato di LeRobot o di E1–E4**. Assicurarsi che le due directory preesistenti `src/action_head/` e `src/vla_jepa_offline/` siano presenti sul cluster.

## Percorsi già configurati

Il file `src/action_head_embedding/configs/action_head_embedding.yaml` contiene esattamente:

```yaml
pretrained_path: /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace/checkpoints/wm_mixture_training/wm_only/checkpoint_A
output_root: /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace/checkpoints/action_head_embedding
```

Il programma riconosce `checkpoint_A` come slot di training WM-only e legge automaticamente il modello da **`checkpoint_A/pretrained_model/`**. La directory di output contiene direttamente gli slot `checkpoint_A/` e `checkpoint_B/`. **Non legge mai lo stato dell'optimizer del WM-only:** è un nuovo stadio, con optimizer e scheduler propri.

**Attenzione alla sorgente:** il job WM-only alterna e sovrascrive i propri slot A/B. Per confronti sperimentali riproducibili, usa un checkpoint WM-only stabile/snapshot; se il path configurato viene sovrascritto prima dell'inizio di questo training, potresti partire da pesi diversi. Dopo il primo salvataggio, il resume di questo secondo stadio carica soltanto i propri slot `action_head_embedding/checkpoint_A|B`, non il WM originale.

## Operazioni durante il training

1. Qwen + DiT sono caricati dal checkpoint WM-only; il World Predictor è disabilitato **nel secondo stadio** (pesi del World Model non servono al forward della DiT).
2. Congela Qwen e addestra la DiT esistente, senza reinizializzare alcuna proiezione.
3. Crea `nn.Parameter` BF16 con i dati della sola riga di `<|embodied_action|>`.
4. Un forward hook temporaneo intercetta il modulo `get_input_embeddings()`, rimpiazza funzionalmente le 32 occorrenze con quel vettore, quindi viene rimosso al termine del forward.
5. La DiT riceve le 32 rappresentazioni contestualizzate di Qwen. Il backward attraversa Qwen (senza aggiornare i suoi pesi) e raggiunge il parametro separato BF16. `qwen_gradient_checkpointing: true` riduce la memoria conservando il grafo necessario; in train Qwen è in modalità `train()` per attivare il checkpointing HF, ma `requires_grad=False` su tutti i suoi pesi. In validation è in modalità `eval()`.
6. L'optimizer usa due gruppi: DiT `1e-4` e embedding BF16 `1e-3` (configurabili). Il LR dell'embedding è separato perché i piccoli aggiornamenti possono scomparire in BF16. Entrambi seguono warmup + cosine decay come nell'AH precedente.

La DiT usa ancora il **forward flow matching originale** e `repeated_diffusion_steps=8`. Le azioni vengono normalizzate in MIN_MAX e il dataset ha la stessa sampling policy bilanciata dei training precedenti. I valori di LR non sono risultati di una ricerca: sono impostazioni iniziali, da validare sperimentalmente.

## Salvataggio e resume

Ogni epoca produce un checkpoint LeRobot **standard** e il trainer state in uno dei due slot alternati:

```text
checkpoints/action_head_embedding/
  checkpoint_A/                     # uno dei due slot
    pretrained_model/
      config.json
      model.safetensors             # soltanto LeRobot, NO vettore extra
      policy_preprocessor.json
      policy_postprocessor.json
      policy_postprocessor_ur5e.json
      ...
    trainer_state.pt                # AdamW, scheduler, RNG, embedding BF16 esatto
    metadata.json
  checkpoint_B/
    ...
  metrics.jsonl
```

Prima di ogni esportazione si copia il vettore BF16 nella **riga originale** della matrice Qwen: non si ricreano 32 token, non si cambia vocab/tokenizer e non si aggiungono parametri in `model.safetensors`. Non si ripristina il vecchio valore in memoria. L'hook del training continua a sostituire la riga anche negli step successivi.

Al resume si carica **l'ultimo slot valido** in base a `sequence`, la policy LeRobot standard, il vettore BF16 dal trainer state, optimizer, scheduler, RNG, epoca e step. È richiesto YAML/split invariato come nel trainer E1–E4. Un nuovo run con output vuoto parte invece dal checkpoint WM-only configurato.

**Il controller non richiede modifiche**: carica normalmente il `pretrained_model/` esportato e trova già la riga aggiornata all'ID originale.

## Installazione e lancio cluster

```bash
cd /mnt/beegfs/a.cuciniello9/vla-jepa/vla-jepa-workspace
unzip -o /path/al/file/action_head_embedding_package.zip -d .
mkdir -p logs

export TRAINING_ROOT=/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training
export PYTHONPATH="$PWD/src:$PWD:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"

# Preflight CPU: il checkpoint WM contiene Qwen + DiT + World Predictor?
python -m action_head_embedding.train \
  --config src/action_head_embedding/configs/action_head_embedding.yaml \
  --preflight-checkpoint

# Preflight CPU: split dataset e normalizzazione delle action.
python -m action_head_embedding.train \
  --config src/action_head_embedding/configs/action_head_embedding.yaml \
  --stats-only

# Test CPU indipendente da GPU e pesi giganteschi:
python -m unittest action_head_embedding.tests.test_embedding -v

# Smoke DDP (4 GPU): equivalenza dei z iniziali, hook, gradienti BF16,
# update effettivo su UN solo step, breve validation, save nello slot smoke.
sbatch --export=ALL,MODE=smoke slurm/action_head_embedding.sbatch

# Poi verifica resume + sincronizzazione riga esportata:
sbatch --export=ALL,MODE=verify slurm/action_head_embedding.sbatch

# Training su 4 GPU, validazione a fine epoca; stesso comando = resume.
sbatch slurm/action_head_embedding.sbatch
```

Lo smoke **non contamina** gli slot del training definitivo: salva in `checkpoints/action_head_embedding/smoke/`. `--smoke-verify` legge quel checkpoint e verifica il resume. Nel normale training non sono eseguiti controlli del gradiente/delta BF16. La normale `clip_grad_norm_`/gestione delle loss rimane invariata.

## Risorse e limiti di verifica

Il costo di backward è maggiore che in E1–E4, perché il gradiente deve attraversare Qwen fino all'embedding BF16, anche se i suoi 2B parametri non vengono aggiornati. Per questo è previsto gradient checkpointing non-reentrante. Lo script usa la stessa configurazione SLURM da 4 GPU e 7 ore del WM-only precedente; a differenza del WM-only, **il trainer AH salva a fine epoca**, come negli E1–E4. Se un job scade nel mezzo dell'epoca, i progressi dall'ultimo salvataggio sono persi: per il primo run è consigliato lo smoke e verificare le durate di epoca nei log.

Il nuovo codice è stato controllato sintatticamente e testato in CPU con un Qwen fittizio per la propagazione del gradiente e l'esportazione di una sola riga. Un test integrato con **il vero modello HF, il checkpoint WM-only e 4 GPU non è possibile in questo ambiente**: deve essere eseguito sul cluster con `MODE=smoke`, prima di iniziare il job vero.
