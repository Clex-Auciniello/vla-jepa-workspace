# VLA-JEPA Esperimento 2 — Qwen + World Model su tutta Mixture

Questa implementazione riprende il training **WM-only** originale di `vla_jepa_offline` e il **catalogo Mixture, lo split e la politica delle finestre** del precedente `joint_training`. I due package precedenti rimangono invariati.

## Moduli

```
src/wm_mixture_training/
  dataset.py            # combina robot_joint + wm_only; legge solo video e prompt
  batch_builder.py      # RGB uint8 [B,8,224,224,3] -> float [B,8,3,224,224]
  sampler.py            # shuffle e full coverage reale, seed+epoch
  policy.py             # checkpoint DROID 7D, freeze AH e V-JEPA2
  trainer.py            # DDP Qwen+WM, optimizer, scheduler, checkpoint A/B
  train.py              # preflight, smoke, verify e training a tempo
  configs/wm_mixture_training.yaml
  tests/test_pipeline.py
slurm/wm_mixture_training.sbatch
```

**Dipendenze repo:** `src/joint_training`, `src/vla_jepa_offline`, `src/action_head` originali e la versione LeRobot con fix causale (`_causal_video_embeddings`). **Non modificare** il codice del training congiunto esistente.

## Dataset, finestre e supervisioni

Legge `/mnt/beegfs/a.cuciniello9/datasets/mixture_training/metadata/manifest.jsonl` tramite `joint_training.dataset.load_splits()`:

- **Tutti** gli episodi `train` originariamente `robot_joint` e `wm_only` diventano un unico dataset **video+prompt, senza action**.
- Esclude gli episodi `ood_test` (task `00`, `05`, `10`, `15`) e lascia in validation le 24 traiettorie merged già separate.
- `Exploration`: usa **solo** gli start/prompt di `window_prompts` originali, senza allineare o inventare l'ultima finestra.
- Merged, rollout e Plays: `stride_plus_final` (aggiunge start finale se necessario).
- Human: `stride_only`; se non c'è una vista gripper, la front viene duplicata *nel batch*, mai nel PKL.
- Una finestra di 8 frame appartiene sempre a **un unico episodio**.
- Le osservazioni terminali aggiunte ai rollout sono quelle già presenti in `mixture_training`; in questa fase sono semplicemente frame video, le action 7D non vengono caricate.

`load_splits()` controlla anche la presenza di `action_stats.json` per la compatibilità con il manifest; **le statistiche non entrano nella loss WM né nel batch**. I processor action vengono serializzati solo per rendere esportabile il checkpoint completo verso lo stadio AH.

## Modello e loss

Checkpoint iniziale: `checkpoints/base` contenente `config.json` e `model.safetensors` (architettura completa 7D, come il precedente package joint). È richiesto **lo stesso checkpoint base originale**, non il risultato del joint training; altrimenti gli esperimenti non sarebbero un confronto a parità di partenza.

| Componente | Modalità |
|---|---|
| Qwen3-VL | `train()`, con gradient checkpointing |
| World Predictor | `train()` |
| V-JEPA2 encoder | `eval()`, `requires_grad=False` |
| DiT Action Head | `eval()`, `requires_grad=False` |

Ogni batch contiene soltanto le due viste e il prompt. Il `VLAJEPAPolicy.forward()` restituisce `wm_loss` **non moltiplicata per 0.1**, come nel trainer WM originale, perché **non riceve action**. Nessun denoising, nessun `repeated_diffusion_steps`. `causal_world_model_context=True` obbligatorio. La policy salva comunque tutti i pesi, inclusa la DiT congelata.

Le immagini sono già RGB 224×224; unicamente uint8→float `[0,1]` e HWC→CHW prima dei processor visivi pretrained. Nessuna nuova crop/augmentation/resize; nessuna propriocezione.

## Ottimizzazione e full coverage

- **4 GPU**, batch **4/GPU**, **2** microbatch in gradient accumulation = **32 finestre video / optimizer step**.
- Un **unico stream** unificato: non esistono pesi `joint_stream_weight` o `wm_only_stream_weight`, né `source_sampling` o bilanciamento dei task.
- **Una vera epoca** comprende tutte le finestre del manifest di training **una volta** (fino a 31 ripetizioni necessarie per chiudere l'ultimo batch globale di 32); tutte sono state incluse prima dell'inizio dell'epoca successiva.
- **Stesso seed 1000** su ogni rank. Shuffle deterministico `1000 + epoch`, mai `seed + rank`. I rank consumano segmenti diversi dello stesso ordine globale.
- AdamW con learning rate diversi per Qwen (`1e-5`) e World Predictor (`1e-4`) e warmup+cosine. **I learning rate sono preliminari**, come per il training congiunto.
- Se una vera epoca dura più di sette ore, il job si ferma **a metà epoca** e riprende esattamente dallo step successivo con la stessa sequenza di finestre.

## Checkpoint e Slurm

- Slurm: **7 ore**, partizione gpuq, account/QoS specificati, 4 GPU, 16 CPU, esclusioni come lo script Action Head.
- Stop applicativo dopo **410 minuti** dall'ingresso in Python, salvo checkpoint allo stop.
- **Due slot soltanto**, `checkpoint_A` e `checkpoint_B`, sotto `checkpoints/wm_mixture_training/wm_only/`. Salva ogni **500 optimizer step**, ad **ogni fine epoca** e allo **stop temporale**; sostituisce sempre lo slot più vecchio, preservando quello più nuovo durante la scrittura.
- Resume da slot più recente valido con `optimizer`, `scheduler`, RNG di ciascun rank, numero epoca, offset dello step e modello completo.
- Il file `pretrained_model/` nel checkpoint è caricabile con `VLAJEPAPolicy.from_pretrained()` per il successivo Action Head training; i processor serializzati sono quelli di default MIN_MAX per le action Mixture, non impiegati in questa fase WM.
- Smoke test in `checkpoints/wm_mixture_training/smoke/`, separato dal training reale.
- Validation solo WM raw sulla validation del merged ogni cinque epoche complete, quando resta tempo sufficiente.

## Installazione

Dalla root di `vla-jepa-workspace` (dove sono già presenti i package `joint_training`, `vla_jepa_offline`, `action_head`):

```bash
unzip -o /percorso/vla_jepa_wm_mixture_training.zip -d .
mkdir -p logs

TRAINING_ROOT="/mnt/beegfs/frosa/Multi-Task-LFD-Framework/repo/Multi-Task-LFD-Training-Framework/training"
export PYTHONPATH="$PWD/src:$PWD:$TRAINING_ROOT:$TRAINING_ROOT/multi_task_il/datasets:${PYTHONPATH:-}"

# Preflight CPU: inventario, nessun modello scaricato.
python -m wm_mixture_training.train \
  --config src/wm_mixture_training/configs/wm_mixture_training.yaml --preflight-only

# Test CPU (solo il codice dataset/sampler/checkpoint, no GPU).
python -m unittest discover -s src/wm_mixture_training/tests -v

# Smoke DDP 4 GPU (un optimizer step, validation breve e export checkpoint).
sbatch --export=ALL,MODE=smoke slurm/wm_mixture_training.sbatch

# Verifica che lo smoke checkpoint sia effettivamente ricaricabile.
sbatch --export=ALL,MODE=verify slurm/wm_mixture_training.sbatch

# Training normale; stesso comando per riprendere dopo il walltime.
sbatch slurm/wm_mixture_training.sbatch
```

**Verifiche locali:** test CPU di costruzione batch misti robot+human, esclusione action, shuffle full coverage, resume deterministico, selezione dei checkpoint; compilazione Python. **Non eseguito sul cluster/A100**: prima di un job da sette ore eseguire lo smoke; la memoria con 4 finestre GPU deve essere verificata su hardware reale.
