# VLM
How to convey layout information to VLM - a taxonomy
- 4 text-line coordinates
- 1 by one coordinates
- only the initial coordinate (starts here, and ends here)
- no layout grounding

A loss function which also trains the attention more explictly?
We only need to pay attention to the visual tokens of the current line being transcribed.
Efficinet like Unlimited OCR??
First do interpretability studies.
Vision Transformers need registers paper
Training recipe - you don't need to train on one page atomically - we can also train text-line level.




# Traditional Pipeline Updates
how does the current production recipe - page-2 finetuned CRAFT, does not recrop the text-line images of page 1
update the OCR text-line crop strategy

Input: Manuscript Image
Output: Page-XML file with Golden Unicode Transcriptions,

## Updated OCR text-line image crop strategy
okay great! now, I want you to use the manuscript_benchmark to update, improve and verify the text-line cropping and unwrapping strategy of our production pipeline. We have git commited the current state of the production repo, so you can make changes to the production app directly after doing some initial diagnostic checks. 

try out a new text-line image cropping strategy described below using the manuscript_benchmark (the new unwrapping and cropping strategy should give better results compared to the benchmarking we did right now (WITH AND WITHOUT CRAFT fine-tuning ablation)):

Right now, In the production app in this repo, I assume that if CRAFT misses a character we add nodes in the layout mode GNN. Then while cropping the text-line to form text-line image and transcription pairs, we use heuristics to do the cropping? I want to know exactly what heursitics are we using in such cases? And regarding this, here is the idea I have in mind:
Now, instead of adding a point node, the user draws a box around the missed character (and the centroid of the box becomes the node). A gaussian is drawn using the box as the CRAFT strong supervision label? if the user just adds a point node, a gaussian is drawn around that point using statistical hueristics as the label for strong supervision of CRAFT. So I was wondering if we can use this user drawn CRAFT bounding box to do the downstream text-line image cropping and (and unwrapping when necessary)? will this make things better than what heuristics we do at the moment (if we do them at the moment?)? So in regions of a text-line where user has manually added nodes by marking bouding boxes, please them to do the cropping (the heuristic can make the crops too small, or too big!! so we need to rely on the humans bounding box annotations where possible). 
Please see "toy_circular_layout" dataset, page 35 where this can be tested to make the text-line image crops. The text-line image crop, which has ground truth transcription "जंजांजिंजींजुजूंजृंजॄंजॢंजॣंजेंजैंजोंजौंजंजःझंझांझिंझींझुंझूंझृंझॄंझॢंझॣंझेंझैंझोंझौंझंझःठंठांठिठींठुठूंठृंठॄंठॢंठॣंठेंठैंठोंठौंठंठः" can be much better. You can also refer to text-line crops from other parts of toy_circular_layout.

We would also want to depriciate allowing users to add a node as just a point (the user must draw a bounding box). 
So in other words, as the OCR model learns from (text-line image, transcription) pairs, the text-line image has to be cropped and unwrapped properly - so it should make use of the user annotations of CRAFT bounding boxes (which it does not right now) - as the text-line crops directly depend of the character detection which CRAFT does and the GNN outputs.

By doing this, the downstream inputs of the OCR model will be better (even if CRAFT predictions failed and required human bounding box annotation). Otherwise I think we will run the risk of OCR model learning the golden transcription labels on incorrect inputs!. Do you understand what I mean? 

Use GPU 0 and GPU 2.
Use tmux, and do common sense checks.
Verify that the new imporved text-line cropping and unwrapping strategy performs better (as compared to the benchmarking we did now: toy13_production_app), and only then will I commit the repo.
Be precise. Do not make unnecessary changes, and make sure we don't cause unneccessary upstream or downstream bugs. So scope out the update well.


Before updating the production app, please make sure you understand what we're trying to do and check with me. 
Ask me any clarifications if required.




## Current CRAFT annotation recipe:
far off node delete - used for negative training
node or multiple nodes deleted and box or multiple boxes drawn close to it or around it - boxes always used for positive training, deleted nodes(s) not used for negative training
box drawn in far off place - used for positive training.
experiment with color of mask?? how does it work exactly?

also retrain on bounding boxes drawn around CRAFT's own predictions?


## DOMAIN KNOWLEDGE
### Character (and Grapheme Cluster) Detection
Fully Local



### Layout Analysis and TEI
Requires Global Image Geometry Understanding, as well as text understanding! 
Two graphemes can we very close together and may look like they belong to the same text-line or text-region, but the contents and "=4" like text may determine which text-region/text-line it belongs to.
Right now, nodes can get text-region annotation. But these can become more nuances as per TEI. 


### Character (and Grapheme Cluster) Recognition
Fully Local


### MISC TRADITIONAL PIPELINE IMPROVEMENTS NOTES
- Gemini prompt - don't add spaces!
- Workflow
    - read GDL chapter
    - make synthetic manuscript data
    - use the research harness to improve.
    - repeat.
- vadakautuhala is actually a reviewed layout, it just not showing.
- JIT is awesome and a good invariant and  abstraction, but if CRAFT, GNN finetuning are disable, we can pre-infer the next few pages for good inference.
- are we automatically deleting white spaces from the predictions (ONGOING)
- the finetuning panel is taking up too much space. 
- GNN does not train when less than 10 nodes? why? craft_ft_4 (we do have more than 10 nodes easily - even before manual addition of additional nodes)
- OCR model should not learn from (cropped text-line image, transcript) pairs, if the CRAFT predictions of the grapheme clusters of that text-line have been manually added (more than 20% or so). This is because the cropped text-line image itself is bad due to bad CRAFT predictions.
- finetuning craft - can we augment? rotate many times!! right now it is not robust at all.
- GNN
  - GNN finetuning augmentation jitter was not working? as it was based on node size? we can base it on median page spacing instead...



















































