CRAFT annotation:
far off node delete - used for negative training
node or multiple nodes deleted and box or multiple boxes drawn close to it or around it - boxes always used for positive training, deleted nodes(s) not used for negative training
box drawn in far off place - used for positive training.

when the base CRAFT heatmap is weak, the use manually adds bounding boxes around characters. In this case to crop text-line images, CRAFT annotated bouding boxes should be considered while cropping which would be better than the heuristics we do not


______________________________
Please investigate an issue with the CRAFT finetuning of the production app not working as expected described below. 

To investigate this let us not use the full experiment harness for this. Instead please use a smaller simpler faster specific harness using the toy dataset app/input_manuscripts/craft_toy_data to verify improvements. This toy dataset has ground truth gold transcriptions, and also has been annotated using CRAFT bounding boxes (to finetune CRAFT).
So first benchmark the current production app strategy (which is different than the winning recipe in experiment C harness in terms of the positive and negative data preparation of CRAFT finetuning - so please study this difference too, as this might matter for this task)

Right now, while annotation the toy dataset, we observed the following issue:
- both pages of the dataset are identical
- on first page, CRAFT got 1 character right, 1 character needed to be _moved_(delete a node, and draw a box), and one character needed to be added (draw a box)
- then all three nodes were connected to form a text-line in graph format for page 1
- then in read mode, the pretrained OCR model was able to correctly identify the text in page 1 "ककक" from the text-line image crop (so the crop was actually not bad despite - perhaps the heuristics worked) 
- here is what failed importantly: for page 2, despite craft being finetuned, and page 2 being identical to page 1, the CRAFT predictions were wrong again, making the same mistakes. So it seems like craft has not learnt at all. So with this incorrect predictions, after getting predictions by GNN and OCR model, the final downstream prediction would have been "कक" instead of "ककक". Ofcourse, given that CRAFT failed again by not really learning anything, i had to reannotate page 2 CRAFT using boxes (one node _moved, one added).

So I want you please investigate the cause of this CRAFT failing to learn issue we observed while annotating the toy dataset.

The dataset has just 2 pages. Use page 1 for finetuning modes, and use page 2 for evaluation and verification (TextEdit and Page CER).
Call this simple and fast harness experiment D.

Once the investigation is complete, I would also like you to try out a new text-line image cropping strategy described below using the same fast harness:
Right now, In the production app in this repo, I assume that if CRAFT misses a character we add nodes in the layout mode GNN. Then while cropping the text-line to form text-line image and transcription pairs, we use heuristics to do the cropping? I want to know exactly what heursitics are we using in such cases? And regarding this, here is the idea I have in mind:
Now, instead of adding a point node, the user can draw a box around the missed character (and the centroid of the box becomes the node). A gaussian is drawn using the box as the CRAFT strong supervision label? if the user just adds a point node, a gaussian is drawn around that point using statistical hueristics as the label for strong supervision of CRAFT. In any case we do have a gaussian. So I was wondering if we can use this CRAFT label gaussian to do the downstream text-line image cropping? will this make things better than what heuristics we do at the moment (if we do them at the moment?)? 
We would also want to depriciate allowing users to add a node as just a point (the user must draw a bounding box)


________________________
keep in mind that later on we might implement a strategy which does old pages re-cut, an OCR retrain from the base on all re-cut pages. 

PAGE 1 (0 - CGO)
Very bad CRAFT - manually added nodes
GNN - manually added edges
OCR model - bad text-line images due to bad CRAFT (and it's trained on it) 

PAGE 2 (1 - CGO)
PAGE 3 (2 - CGO)



so the production app right now is closer to experiment A, with no re-cut and re-sync.

please train GNN if the nodes is less than 10
________________________________________
TOOL IMPROVEMENTS NOTES
- Gemini prompt - don't add spaces!
- Workflow
    - read GDL chapter
    - make synthetic manuscript data
    - use the research harness to improve.
    - repeat.
- vadakautuhala is actually a reviewed layout, it just not showing.
- near by node neighbours learn faster than far away node neighbours...(for craft finetuning..)
- JIT is awesome and a good invariant and  abstraction, but if CRAFT, GNN finetuning are disable, we can pre-infer the next few pages for good inference.
- are we automatically deleting white spaces from the predictions (ONGOING)
- the finetuning panel is taking up too much space. 
- GNN does not train when less than 10 nodes? why? craft_ft_4 (we do have more than 10 nodes easily - even before manual addition of additional nodes)
- OCR model should not learn from (cropped text-line image, transcript) pairs, if the CRAFT predictions of the grapheme clusters of that text-line have been manually added (more than 20% or so). This is because the cropped text-line image itself is bad due to bad CRAFT predictions.
- finetuning craft - can we augment? rotate many times!! right now it is not robust at all.
- GNN
  - 
  - GNN finetuning augmentation jitter was not working? as it was based on node size? we can base it on median page spacing instead...

_________________
okay great. Note that we still have 24 hours we can use GPU 2 fully. Let us make the most of it. Keep iterating, ideating, screening, juxtaposing, repeat!.
  Make sure you clean up space safely by deleting failed or old candidate run's finetuned models. Use dedicated subagents if required (especially for ideating,
  as previous ideas should not bias the subagent's context - they should only be like inspiration to an artist). Maintain experiment hygiene, and do common
  sense checks. I will now be back tomorrow.
__________________



















Act as an expert in Deep Learning, Data effiency, use of domain knowledge and inductive biases, domain adaptation, model retrofitting, LLM+verifer scientific discovery (here we want to discover better pipeline "function" which does the task of transcribing an input image to output unicode text in  Page-xml format better, more data efficient and learn quicker), and Stage-wise supervised fine-tuning of a model cascade.

In this application, we have a pipeline which digitized historical manuscripts with complex layouts. In step 1, CRAFT detects the character locations, then a GNN connects characters belonging to the same text-line together, next text-lines are cropped (and unwrapped), and then finally a CNN-BiLSTM-CTC detects the contents of the text-line images in Unicode Format.

The repository also has a LLM+verfier harness. This harness can be used as follows:
The LLM (You) comes up with better and better recipes which may involve (updated finetuning hyperparameters, domain adaptation, augmentation, new recipe design, algorithm updates, or any other pipeline updates) and the verifier checks and quantifies which recipes helped significantly (using metrics TextEdit and Page CER).

Using this LLM+verfier harness, I want you the LLM to brainstorm and update the current CRAFT finetuning recipe and the downstream text-line image cropping and unwrapping recipe, based on the following observations below. We expect the newer discovered recipe to be better than the current recipe: where we finetune CRAFT, finetune GNN, finetune OCR model (and do not remove white spaces)


Focus on the below points to come up with candidate recipe improvements. You have 48 hours to brainstorm, evalaute, filter, investigate failure cause, juxtapose winners, brainstorm - repeat:

- while finetuning CRAFT can we do some data augmentation? I noticed that rotating an image makes CRAFT fail on some characters which it had previously learnt to detect. It is also not Translation equivariant.
- can we do some form of domain adaptation, where we use correctly predicted nodes by CRAFT from Text-lines which have _not_ received any manual user edits, to adapt the CRAFT model to the target manuscript? (but don't consider weak supervision finetuning right now). Maybe a mix of already correct, and user corrected nodes can do good..
- please check if any hyperparameters can be tuned better so that we get a better curve. The Gaussian label mean vector and covariance matric, spacing between gaussians, (this might connect to using correctly predicted characters by CRAFT for finetuning). These are important because the downstream text-line image cropping relies heavily on CRAFT outputs (and also relies on ink based heuristics - which are also very important)
- the text-line cropping and unwrapping algorithm (which uses the CRAFT heatmap and the GNN predicions, and ink based binarization heuristics) can be made to have higher recall and less precision in the following sense: right now the algorithm crops mantras and diacritics probably coming from adjacent text-lines from above or below using a heuristic algorithm. This heuristic cropping is especially has higher precision when a text-line is also getting unwrapped. So perhaps we can slightly loosen the cropping and make it have a bit more "high recall" i.e all the ink from the current text-line is present, but ink from adjacent text-line can also be present, instead of it having "high precision" i.e what ever is cropped contains ink from the current text-line, but ink from the current text-line can also be left out from the crop along with ink from the adjacent textline. I know for a fact from visual inspection, that for circular manuscript, the unwrapped and cropped text-line images have high precision, but low recall (which we need to fix). With this ablation, I am hope that CGO-GO difference in larger in experiment C harness than experiment A harness for manuscript circular layout - due to compounding effects we might get due to recutting and resyncing based on heatmap predictions by finetuned craft.

Please think carefully when brainstorming ideas and use dedicated subagents for each candidate recipe/pipeline change proposal. Use dedicated subagents to juxtapose previous winning strategies in n+1 round of coming up with the ideas. You may also run diagnostics to know what is going wrong, but make sure the diagnostic doesn't become data leakage and straight up cheating.

Take your time in understand the pipeline, the harness, brainstorm initial round of candidates, and see if anything needs to be changed in the harness itself before launching the candidate recipe runs (because we first need the harness fixed before comparing the candidate performance)



Important points:
- First please study and understand the current pipeline and finetuning recipe in the harness (this is different than the one deployed in production app right now), and think about it carefully from a "fine-tuning of a model cascade" lens, and how we can get compounded effects by finetuning the core CRAFT model.
- You may add opt-in code paths in src/craft_finetuning/ and app/recognition/line_segmentation/, selected only by the Experiment C switches, as long as production defaults stay byte-identical and unit tests prove it." Otherwise it will stop and ask the first time it needs to.
- you have the next 48 hours so think and plan carefully and use this time fully.
- Use GPU 2. Use GPU 1 too if it is free. Avoid Out of memory errors.
- clean up space by deleting finetuned models of failed candidate recipes from time to time.
- Use conda environment "gnn_layout" of user "kartik"
- Use tmux to launch runs so that I can log off
- do not corrupt your context by opening entire Page XML files at once.
- use dedicated independent subagents where required. Do common sense checks, independent health checks, experiment hygiene. Prompt these subagents well with the technical roles we expect them to play. "Act as a .."


Run the autonomous Experiment C recipe search: follow "Autonomous recipe search" in
experiments/downstream_ocr/EXPERIMENT_C.md. Start from the decision log and run rounds
until a stop rule fires.
Budget: 48 GPU-hours of GPU 2. Use GPU 1 also if free.
Parts in scope: CRAFT, cropping and unwrapping.
Do not ask me to choose winners; apply the runbook's rules. Ask me only before a production
change or a deviation from the runbook. Finish with the final report.



  Repository and rules                                                                                                                                       
  - AGENTS.md, ENGINEERING_DOCTRINE.md, VISION.md                                                                                                            
  - RESEARCH_HARNESS.md (the LLM+verifier contract; promotion vs production adoption)                                                                        
  - METRICS.md (TextEdit and Page CER; what clean_string strips)                                                                                             
                                                                                                                                                             
  Experiment C: design, harness, baseline, runbook                                                                                                           
  - experiments/downstream_ocr/EXPERIMENT_C.md: all of it. "What Experiment C measures",                                                                     
    "Autonomous recipe search" (rules, tools, compounding, decision log), "Current baseline",                                                                
    "Caveats, open decisions", "Specification", and the "Record" (the revision-2 audit says                                                                  
    how the harness differs from the GUI)                                                                                                                    
  - app/tests/logs/expC_r2/_aggregate/report.md (the incumbent's numbers)                                                                                    
  - experiments/downstream_ocr/experiment_c.py (cells, ladders, couplings, recipe switches)                                                                  
  - experiments/downstream_ocr/craft_ladder.py (sync, overlay of CRAFT_k detections)                                                                         
  - experiments/downstream_ocr/runners.py (crop preparation, crop overrides)                                                                                 
  - experiments/downstream_ocr/scripts/expc_gpu_queue.py, expc_checks.py, expc_aggregate.py,                                                                 
    expc_compare.py                                                                                                                                          
  - experiments/downstream_ocr/tests/test_experiment_c.py                                                                                                    
    local_polygons_stable_unwrap.py, local_polygons.py, unwrap.py, geometry.py, ocr_crops.py,                                                                
    registry.py
  - app/gnn_inference.py (generate_xml_and_images_for_page: layout to PAGE-XML and crops)
  - app/recognition/pagexml_line_dataset.py (how training crops are cut)
  - PRODUCTION.md, sections "Production OCR Crop Boundary" and "Production Layout Save Boundary"
  - RESEARCH_HARNESS.md, section "2. Text-Line Segmentation To OCR Crops Harness" (earlier
    crop-strategy work)

  GNN and OCR (fixed in this search, but in the cascade)
  - src/gnn_training/gnn_finetuning.py; experiments/downstream_ocr/configs/gnn_finetuning_no_deleted_nodes.yaml
  - GNN_PRETRAINING_IMPROVEMENTS.md
  - experiments/ocr_[recipe_]iterations/README.md and RECIPES.md (OCR recipes and rejected ideas)
  - app/recognition/active_learning_recipe.py 











































Can you please investigate the LLM+verfier experiment harness regarding the following issue? Suggest me how we might handle this going ahead. Ask me for clarifications if required.

Right now, when OCR model is being finetuned on page 3, it is training on the original text-line image crops of that page (derived from the original pretrained CRAFT heatmap + ink heuristics. These text-line crops are NOT derived from the 2 page finetuned CRAFT and GNN right? So this is something we should be considering). What could happen when doing on test set of that fold is that: 3 page finetuned CRAFT can crop text-line images in such a way that causes a distribution drift from the text-line image crops the OCR model has seen. So in some sense the CRAFT, GNN and OCR are being finetuned independently, and not in "harmony" - whatever that could mean. Similarly, the finetuned CRAFT can also throw off the GNN from the distribution it is used to? How can this problem be handled properly? I guess the heirarchy of dependence is: CRAFT->GNN->OCR model, with the OCR model being the most downstream one.


Please study the architecture of CRAFT and understand it well. 
You have all day to brainstorm, test, filter, juxtapose, brainstorm - repeat. 
Keep cleaning up failed candidate finetuned models (but keep track of the learning we get from them to brainstorm better.)
Initially only use the manuscripts circular_layout, and dense layout as testing ground. Once we have a winning recipe, then apply it to the remaining 3 manuscripts in experiment A.
Clear up space safely from time to time by deleting failed candidate recipe finetuned models.

Do not let your context be corrupted by side quests. Use dedicated subagents if required.
Use conda environment "gnn_layout" of user "kartik"
Use tmux to launch runs so that I can log off

I will be back tomorrow morning after 24 hours.


___________
- Recipe 2 inspiration: why does fine-tuning CRAFT on dense_manuscript give slightly worse downstream TextEdit and Page CER? probably because some human corrections make the signal from the expected CRAFT label confusing between what to add and what to delete. Many times the user can delete a node, only to add a new node not far away from the node user just deleted (when the user just wanted to adjust the node location). Use such nodes, can give confusing signals. Perhaps we can consider other types of node edits: which are added anew (without adjustment), or deleted altogether (without adjustment). Please study the kinds of edits dense_manuscript has received and think about this how to handle this to disentangle mixed signalling. Similarly, sometimes nodes are deleted by user not because they were false positive - but because of incorrectly added nodes by user. i.e user adds a node, realizes they made a mistake, and then delete the node. In other words, this can confuse the finetuning. (a node which is added and then deleted in the same session should not count a as a negative finetuning)
_________

In this application, we have a pipeline which digitized historical manuscripts with complex layouts. In step 1, CRAFT detects the character locations, then a GNN connects characters belonging to the same text-line together, next text-lines are cropped (and unwrapped), and then finally a CNN-BiLSTM-CTC detects the contents of the text-line images in Unicode Format.

Right now, the GNN and CNN-BiLSTM-CTC can be finetuned on target manuscripts. However, CRAFT cannot. Your task is to enable finetuning of CRAFT aswell. The current implementation of CRAFT does not provide fine-tuning code. You task is to write fine-tuning recipe code which allows us to fine-tune the current pre-trained CRAFT model. To do this, you may refer to the code in pseudo-CRAFT directory  (See pseudo-CRAFT/README.md), which has the fine-tuning code of a reimplementation of the original CRAFT paper. However this code will need to be adjusted to allow us to finetune the our CRAFT model - because the architectures of the pseudo-CRAFT model and our CRAFT model differ. To do this, we will need to act as an expert in retrofitting pretrained model weights, to find the right fine tuning recipe and hyperparameters to finetune our CRAFT (not the pths files pseudo-CRAFT provides).

There are two ways we can finetune CRAFT.
1) Strong Supervision (see pseudo-CRAFT/proposed_strong_supervision.md)
2) Weak Supervision - To finetune CRAFT using weak supervision, or for verification metric reasons, we need the Ground truth Transcript to identify the _number_ characters (or Grapheme Clusters) present in that word (text-line in our case). We can get this information by using a modifed version of app/get_graphemes.py. The number of nodes in the text-line (in the graph based format) is a weaker signal because number of nodes in the text-line do not always match the number of Grapheme Clusters. Hence we can use this mismatch as one way to quantify detectection improvement due to finetuning. For example: before finetuning, the difference between number of nodes in text-lines and actual number of grapheme clusters in the transcript(nodes) on held out pages was _more_, as compared to the difference after finetuning on 1,2,3 pages and and so on. We can also use metrics of downstream tasks like the object level metric G-F1@50, and TextEdit and Page-CER as guards and checks.

I think strong supervison should take less time than weak supervision finetuning, so let us start with Strong supervision finetuning. Weak supervision can be used too - but we need to consider GPU VRAM required, and time taken to finetune a page (as we need to keep them low).

Text-lines where the number of graph nodes in text-line not exactly matching the number of grapheme clusters in transcript in one type of CRAFT failure (where the difference is not much). In such cases, the polygon is usually good enough - because the difference between number of nodes and actual number of grapheme clusters is not a lot - so such lines can be used for weak supervision finetuning. However, for some text-lines CRAFT doesn't detect any or most of the graphemes in the lines. In such cases the human user manually adds nodes of the text-line and connects them in the GUI. Then in read mode, the user annotates the unicode transcript of the text-line (giving us the number of grapheme cluster information, and also the exact point locations of the grapheme clusters). But for such lines, the polygons can be wrong (to small) as the polygon preparation code depends on CRAFT predictions, or a heuristic procedure.  We need to keep this in mind. Our heuristically derived polygons (which don't depend on CRAFT) can go wrong - they can too small. So perhaps for such lines, we can use strong supervised finetuning. But while doing this, keep in mind how the GUI of the tools works. Sometimes CRAFT incorrectly detects false positive characters. In such cases, the user manually deletes the nodes in the Layour Mode GUI. We need to think how we can use this signal to finetune CRAFT for such errors. Study how the finetuning happens exactly and come up with a solution which can use this signal for fine-tuning. The manuscript circular_layout has a lot of such false positive detections due to text bleeding. 


In this repo, as we have text-lines and not words, we can consider text-line polygons as word polygons. Our text-line polygons cropping heuristics also use CRAFT to get the polygon (polygons are later used to prepare text-line images by adding the page median color as background color of text lines when preparing dataset for OCR model finetuning). The current Ground Truth Polygons we have in the PAGE-XML files of our data (app/input_manuscripts) implicitly assumes the current non-finetunable version of CRAFT has been used in productions. Make sure you understand this nuance by studing the pipeline to understand what all depends on CRAFT. Due to this, I think object level metric@50% might be less faithful, but the number of grapheme clusters in the ground truth transcripts remains as a gold standard label (but we just need to adapt app/get_graphemes.py properly for this task first.) 


To get the number of Grapheme Clusters per text-line, please study and reuse the code in app/get_graphemes.py. You may modify it a bit for the following reasons:
    - we do not want to consider blank spaces as a Grapheme Cluster (CRAFT doesn't need to detect these)
    - Numbers and English characters need to be detected (because CRAFT needs to be able to detect these)
    - other unicodes like "-", "danda" "double danda" needs to be detect by CRAFT
    - a consonent followed by a halant would also be considered as one Grapheme Cluster.
    - other similar things. For example, I checked that it splits the ZWJ-containing क्‍ष into two units. Its output should not automatically become detector ground truth.
- Consider that the sometimes the images are resized, and CRAFT outputs of can be half the input images size. So keep this in mind.



LLM+Verifier Protocol:
To verify success , we can use the research harness LLM+Verifier protocol we used previously (See VISION.md). However, for this iteration we are focusing on a different part of the pipeline which we haven't focused on before. Also see the "LLM + Verifier Combo:" sections in README.md. Ideally we would like to treat this as a new iteration in "Figure 3" of the imporvement iterations we have previously done using the LLM+Verifier combo protocol using the downstream metrics TextEdit and Page-CER, but we can also have a new metric: difference between number of detect nodes in the text-line and the number of actual grapheme clusters in the Ground truth transcript, and also the object-level layout metrics (which will be less faithful but still useful). The number of grapheme clusters in groundtruth transcripts, and the actual ground truth transcript remain the gold standard labels. This is because calculating the Object-level metrics like G-F1 at 50% threshold might get complicated because of the text-line polygon GT in PAGE-XML label files in "app/input_manuscripts" being dependent of the current non-finetunable CRAFT model - so keep this in mind.
Important: While we want to stick to the protocol, We must only use manuscripts (and pages) where we know which nodes have been manually added/deleted by the user. So you may adjust the  protocol to include only pages of such manuscripts.

MISC NOTES:
- Cnce the backend fine-tuning is working, we will also want to update the GUI and the link to the backend.
- Please study the relavant parts of the Pipeline (the scope of the current implementation of CRAFT), the pseudo-CRAFT code which we can reuse in parts in our fine-tuning recipe (and how data needs to prepared to fine tune it), and the LLM+Verifier protocol (so that we can think of a way to measure iterative improvement in our CRAFT fine-tuning recipe using metrics like: difference between number of nodes and number of grapheme clusters, object level metrics - in addition to the downstream metrics TextEdit and Page CER). See experiments/ocr_recipe_iterations/RECIPES.md
- First focus on getting the finetuning to work by adapting the pseudo-CRAFT finetuning code to find the right recipe and hyperparameters which fine-tunes our CRAFT model effectively.  To do this, do quick iterations using experiments with small data (and train-test data splits) before moving on to the full protocol experiemnts. The "circular_layout" manuscript suffers the most due to CRAFT errors, so perhaps we can start with that manuscript. The fine-tuning recipe doesn't necessary need to follow the exact same strategy like the original craft paper.
- 
- You may try our various ablations, but make sure to clean up space and delete files which are no longer required after the experiements - to save disk space. Keep the original current CRAFT checkpoint backed up.
- Do not read entire PAGE-XML files or other such large files which can corrupt your context.
- Use subagents as required. 
- use conda environment "gnn_layout" of user "kartik"
- Use tmux to launch runs so that I can log off
- Use GPU's which are unused (VRAM free and no 100 percent utilization)

Please think carefully, understand the task, and ask me any clarification questions if required.

