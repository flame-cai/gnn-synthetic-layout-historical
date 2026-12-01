# Benchmarking Production App
In this repository, we have a historical manuscript digitization pipeline which transcribes text by converting historical manuscript page images to unicode format in the form of the standard PAGE XML format. In the pipeline, we use CRAFT to detect characters, a GNN to connect characters (nodes) belonging to the same text-line together, a algorithm to unwrap text-lines and prepare text-line images, and a CNN-BiLSTM-CTC which takes in text-line images and outputs the unicode text contents of the text-line image. All 3, CRAFT, GNN, and CNN-BiLSTM-CTC can be fine-tuned on a target manuscript.

A vision of the repository also refers to using a LLM+Verifier harness to iteratively improve various parts of the pipeline. As a verifier, we used metric TextEdit, Page CER, and also the learning curves (the rate of change in TextEdit/Page CER when the pipeline is finetuned on each new page finetuned). But previously, out datasets were not annotated in a conventions which enabled finetuning of CRAFT. But now, we have created new datasets which do have this convention of user adding a bouding box around characters which CRAFT missed annotation. 

So I want you to benchmark the current production app on the following new datasets:
The new data consists of 13 manuscripts which have the prefix "toy_" in "app/input_manuscripts". THe rest of the manuscript have old type of annotations (without user bounding boxes for CRAFT finetuning) - so we won't be using those.

The benchmark should be fast. For each manuscript, train for 2 pages, and use the remaining 3 for testing. Only do 1 such fold. With this benchmark experiment, we also want to ablate the effect of finetuning CRAFT and not Finetuning CRAFT. We will always finetune GNN and CNN-BiLSTM-CTC (the OCR model).

Before proceeding please confirm where the following is how the production app finetunes CRAFT:
- far off node delete by user - used for negative training
- node or multiple nodes deleted and box or multiple boxes drawn close to it or around it - boxes always used for positive training, deleted nodes(s) not used for negative training
- box drawn in far off place - used for positive training.

# Method Agnostic Self Contained Benchmark
We want to benchmark (and do a single with/without CRAFT finetuning ablation) on the Production app. This is not like the other experiments we have done previously. You may refer to the experiment code as required, but this benchmark should be self contained folder. So please create a new self-contained "benchmarking" repo, which contains the following:
- the manuscript dataset ("toy_" prefix). Copy them here.
- the code for calculation the metrics (TextEdit, Page CER, Learning Curve)
- the .tex figure and table preparation code
- other experiment scaffolding code (which will allow use to set the number of folds, train-test data ratio, any held out manuscript (for this benchmark we wont have any held out manuscripts, but in the future we might), training seeds (right now we only do 1 seed)). Note that right now we want to have 13 manuscripts in the benchmark, but we plan to add more later, so make sure the scaffolding code, the figures, tables etc takes this into account. We also might add new metrics in the future. The current metrics only compare predicted page-xml files to ground truth page-xml files (TextEdit, Page CER, Learning curve), but later metrics can also be about time required for finetuning, time for inference etc. 
- it should be responibility of any method or "function" (the benchmark is being used to test) to convert their predictions to the standard Page-XML format used as the ground-truth. 
However, the training labels each method uses can be different (do not flag this as experiment hygiene issue). Because our pipeline uses bounding box annotations to fine-tune CRAFT, gnn-format edge edits to finetune GNN, and unicode transcriptions to fine-tune OCR model, however a future proposed method can simply just use the PAGE-XML files for finetuning (for example). So it is upto the method to decide which kind of labels it wants to use for it's finetuning.

Hence, please make the code suitable modular with the right invariants and abstractions.

Right now we want to finetune the pipeline for each target manuscript independently, and see how it does better of the test pages of _that_ specific target manuscript only. However in the future we might also want to train of pages of all manuscripts combined, and test on all manuscripts combined.

Although we want to benchmark our pipeline using this self-contained benchmark, we want the benchmark to be agnostic to the function which takes the following inputs and gives us the following outputs. So when designing the method agnostic self contained benchmark, please scope what we mean by the "method" to be benchmarked, which has the following inputs, and which will give the following outputs, with the following metrics being used for comparison:

## Function:
### Input
- Test Images
- Train (Images, Label) pairs. (Labels can be of various kinds based on the model and training recipe: Unicode Transcriptions, Baseline, CRAFT Bounding Box, Graph Edge Edits) Study the "toy_" datasets to know the various kinds of labels available. All models wont necessarily use all labels. But they will be available to use for all methods.

### Outputs
Page-XML files of respective Test Images (which will be compared to the ground-truth PAGE-XML files)

## Metrics
Page CER, TextEdit, Devanagari-relaxed TextEdit
Learning Curve (measuring data efficiency - steeper the better)

So in other words, we will use this benchmark to benchmark our pipeline right now, but we want the benchmark to be such that it can be used to benchmark any other pipeline in the future. The benchmarks just defines the Inputs, the Outputs, and the metrics, and the experiment setup. Does this make sense?

I want to this 13 manuscript benchmark to be an independent, method agnostic, self-contained repo.


# Important notes:
- please study and understand our digitization pipeline, the LLM+Verfier Harness of the old experiments we have done, and how the new method agnostic benchmark will be different (and self-contained - so that it will also have code for metrics. We don't want to rely on old experiments code).
- Before benchmarking our pipeline and doing the CRAFT finetuning ablation, please carefully check if and how our pipeline can fit as one "function" being tested using the method agnostic self-contained benchmark. Do any changes need to be made to make it fit? Ask me for any clarifications or decisions, as we need to be careful to not let the benchmark be biased towards our "function", i.e our pipeline.
- the documentation can be outdated, so rely on the production app code more than possibly stale documentation.
- Once the benchmarking is done, please clean up space by deleting fine-tuned models.
- Use GPU 2, which is free. If any other GPU's are free use them too.
- Ask me for any clarifications if required.
- Ask me for any clarifications if required regarding the method agnostic benchmark preparation.
- Use independent critical subagents as required. Prompt these subagents well with the technical roles we expect them to play. "Act as a .."
- Always do common sense checks to catch any blunders.
- Maintain conscientious experiment hygiene when designing the method agnostic benchmark.
- clean up space by deleting finetuned models of failed candidate recipes from time to time.
- Use conda environment "gnn_layout" of user "kartik"
- Use tmux to launch runs so that I can log off
- do not corrupt your context by opening entire Page XML files at once.
- Study VISION.md, README.md and AGENTS.md to understand the overall context.
- You may refer to the old LLM+Verfier harness and experiment code, but do not rely on it too much.





####################

"Control Loops"
clean up claude scratchpad and memories and other such things..

# Metric
Study which parts of this should be backed up to github!

Page CER, TextEdit, Devanagari-relaxed TextEdit
Learning Curve (measuring data efficiency - steeper the better)
Inference Compute Requirements
Finetuning 

with and without layout comparison:
- cost comparison
- training time
- inference time
- metrics..
type of errors analysis

We want to find a function which takes in a Manuscript Image (n), and previously ground truth annotated manuscript pages (0 to n-1) and outputs the Page-XML file of that page containing the predicted unicode ground truth annotations.


# Diverse Dataset Gives more signal
For the new research harness, we will be using the following manuscripts. More manuscripts can be added in the future.
Each manuscript 
- app/input_manuscripts/craft_toy_3
- app/input_manuscripts/toy_circular_layout
- app/input_manuscripts/toy_dense_layout

We will be adding more datasets progressively, each with 5 pages, with prefix "toy_".

In the new research harness we will have the following experiments:
# Experiment A (FAST)
5 folds train-test data split 
1 page used for training, remaining 4 pages  used for testing.

# Experiment B (SLOW)
5 folds train-test data split 
3 page used for training, remaining 2 pages  used for testing.



I want to clean up documentation and an old LLM+Verfier Research Harness in the repo and prepare a new one. To do this, I want you to study the repo help me copy the concise relevant files in a new folder:

Metric Calculation:

VLM prompts, code, and raw output conversion scripts (we will want to make VLM)



# Inputs
Test Images
Train (Images, Label) pairs. (Labels can be of various kinds based on the model and training recipe: Unicode Transcriptions, Baseline, CRAFT Bounding Box, Graph Edge Edits_

# Outputs
Page-XML files of respective Test Images 

# Metrics
Page CER, TextEdit, Devanagari-relaxed TextEdit
Learning Curve (measuring data efficiency - steeper the better)

# The harness
We want to the harness to be agnostic of the Model and the Fine-tuning Recipe which takes us from the Inputs to Outputs.

# Backup code for
- The metrics
- VLM inference code, and it's raw output post processing handling

# Documentation:
Do a gold standard documentation.
Various label types - CRAFT, edge edits, text-region, main text vs comments (and even more nuanced would be text-region segmentation which understands =4, =3 kinda things..)
Manuscript level annotation: Newar vs devanagari, Easy vs Hard layout

Different Tasks: manuscript specific finetuning, all manuscript finetuning, 1 page learning - 4 page test split (fast iteration, and JIT problem solved)