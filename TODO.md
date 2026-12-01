# Introduction
This file is a draft list of all the things which can be done in the future. We don't want to implement them without the explicit focus and intention of human.

## MISC TOOL IMPROVEMENTS
- Gemini prompt - don't add spaces!
- vadakautuhala is actually a reviewed layout, it just not showing.
- JIT is awesome and a good invariant and  abstraction, but if CRAFT, GNN finetuning are disable, we can pre-infer the next few pages for good inference.
- GNN does not train when less than 10 nodes? why? craft_ft_4 (we do have more than 10 nodes easily - even before manual addition of additional nodes)



## GNN Improvements:
- doing node classification along with edge classification should give better performance and learning curves than the current GNN. Benchmark performance and learning curve of the current gnn on our 5 manuscript folds, with craft finetuning ON.
- use the setting of the current pretrained GNN with the following changes:
- text-line labels
- text-region labels (BUT this is a fuction of "textual understanding" in addition to geometric layout information)
= text-line orientation
- what we know:
    - geometry based point cloud self-supervised part segmentation (wing 1, wing 2, nose, tail - of plane)
    - nodes in a text-region can be connected
    - nodes in different text-regions cannote be connected
    - text region information comes from the geometry patterns formed by multiple nodes (it is more GLOBAL)
- better loading and saving
- better feature engineering? use CRAFT outputs?
- check if all manusripts have region-labels
- big training dataset!! 
 - all 6 manuscipts
 - all 15 manuscripts (region labels)
 - big synthetic data (add circular layouts, more marginalia)
 - region labels
 - instead of KNN-angular 12, can we do knn-3
 - the GNN right now still connects edges to nodes from other text-region (mostly marginalia). It doesn't learn a notion of a node belonging to a text-region. It needs to demarkate between text-regions (as a node-classification task - and then (or in parallel) to the binary edge prediction)
 - fix jitter bug (don't make it depend on font size)
 FAST
 - BIG MODEL, BIG DIVERSE DATA, LONGER TRAINING EPOCHS
 - fix GNN loading model - state_load_dict

## UX
tag lines to exclude from training

TO DISABLE LOGGING KEYSTROKES:
Backend: LAYOUT_EFFORT_LOGGING_ENABLED=false
Frontend: VITE_LAYOUT_EFFORT_LOGGING_ENABLED=false


## Typing fixes
First understand the grouping..consonents, dependent, independent..
No trickle down effects on other typing patterns. try to keep all other behaviour unchanged, but also try to find and maintain abstractions and invaraints.
ऋ, द्भ, dyu

## make demo video
- upload page
- document the image selection criteria, high resolution (CRAFT should be able to detect), reduce min-distance
- fix nodes edges (4000, 8 hyperparams)
- mark regions
- mark orientation
- recognize
- recognize with Gemini
- export as PAGE-XML.