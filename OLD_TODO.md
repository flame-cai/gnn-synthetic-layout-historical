# SAME EXPERIMENT FOR OTHER MANUSCRIPTS

First check if the mansucripts are standardized.

Now I want you add experiment results of two more manuscripts to this figure. 
Do not stress too much about SHA256 and things like that.
Do five folds for the GNN and OCR fine-tuning. For Gemini use the same experiment setup (1 fold, 3 retries allowed). You have approval to use Gemini API key. Please ask me for any clarifications if required. PLease reuse as much code as possible. And keep all writes restricted to the experiments folder.

These are the manuscripts (read only)
- app/input_manuscripts/mahavakyartha
- app/input_manuscripts/dvadasha_mahavakyartha_vicara


#


<!-- 
"he annotations were done with the help of semi-automated workflow"
"Large Number of Conjoins: The total number of
characters in Kuzushiji is very large (our dataset contains
4,645 characters), but their distribution is long-tailed and a
substantial fraction of the characters only appear once or twice
in the dataset."

Historical writing style:
many characters which can be written a single way in
modern Japanese could be written in multiple different ways in
pre-modern Japanese. 

Annotation Criteria:
The layout of Kuzushiji characters does not follow
a single simple rule, so it is not always trivial (or even possi
ble) to express the characters as a sequence. Some examples
of this include characters being written to wrap around or
even integrate into illustrations. Still another practice involves
the use of coded symbols to indicate breaks and continuation
in text. This is a major challenge for systems that assume
the data is in a sequence.  -->




<!-- 
# generate text-line annotation
conda run -n gnn_layout python paper\figures\flowchart\generate_unicode_level_error_visualization.py

# Generate page figure

$env:CONDA_NO_PLUGINS='true'
conda run -n gnn_layout python app/visualize_layout_corrections.py `
  "app/input_manuscripts/circle_new/images/35.jpg" `
  --edge-width 5 `
  --node-radius 12 `
  --outline-width 1

#######
# Prepredict
conda run -n gnn_layout python -m experiments.downstream_ocr.cli prepredict-vlms `
  --manuscript-root app\input_manuscripts\yajn `
  --manuscript-root app\input_manuscripts\dense `
  --manuscript-root app\input_manuscripts\circle_new `
  --output-root app\tests\logs\downstream_ocr_vlm_cache `
  --provider-id claude

hygiene 
# Run Experiment
conda run -n gnn_layout python -m experiments.downstream_ocr.cli run-methods `
  --manuscript-root app\input_manuscripts\yajn `
  --manuscript-root app\input_manuscripts\dense `
  --manuscript-root app\input_manuscripts\circle_new `
  --output-root app\tests\logs\ocr_5fold_new `
  --vlm-predictions-root app\tests\logs\downstream_ocr_vlm_cache `
  --method-id gemini_e2e `
  --method-id openai_e2e `
  --method-id annotation_tool_e2e `
  --method-id annotation_tool_gt_layout `
  --method-id annotation_tool_pred_layout_ft_1 `
  --method-id annotation_tool_gt_layout_ft_1 `
  --method-id annotation_tool_pred_layout_ft_2 `
  --method-id annotation_tool_gt_layout_ft_2 `
  --method-id annotation_tool_pred_layout_ft_3 `
  --method-id annotation_tool_gt_layout_ft_3
 -->

# PLEASE DO NOT IMPLEMENT THESE UNLESS SPECIFICALLY REQUESTED

dynamic KV cache for OCR.
- put the big maps as the held out evaluation benchmark?

######################################

# Circular:
Page-CER calculation for concentric circles?
Prompt Gemini for how to handle circles..
If english predicted, flip the line vertically and try again. Choose the prediction with the least number of english characters.

# Digitization

## Recheck these in dense
व्युहिश्र्वेत्‌=१
छद्रवति=४

torch-geometric 2.7.0





###################

<!-- 
I want you to make a precise edit to how the production "app" in the Read Mode, recognizes text from circular (closed) or curved text lines? Can you please tell me how this happens when no text-line orientatation annotation are done? We know that we explicit annotations are done in the layout mode, we know the right orientation to process the text-line image in. But here, I want you to study what happens when no explicit text-line orientation annotations are present. 
This is important, because in the experiment (C:\Users\intro\Documents\Projects\gnn-synthetic-layout-historical\paper\EXPERIMENT_PROMPT.md) we don't explicitly annotate text-line orientations (along with any other labels) when we use the Traditional Pipeline (Annotation Tool) Off-the-shelf.
For now, please study and help me understand this. And remember that the change is precise (only for curved, closed circular text-line with no explicit orientation annotation), and it should apply to both: the production app, and the experiment (which reuses code from the production app)


Okay great, now I want you to precisely implement an auto-orientation detection for both production app and the experiment, based on the following finding and the identity/rotate_180 candidate metadata:

But we won't use the confidence. We will use the actual predictions.
We observe that whenever the text-line orientation is wrong, the outputs contain many english characters and numbers.
।le2tiseekeuk2utelr2aLंषg१२I2R2lr2titlःtLgए२२१८२
In comparison, passing correctly oriented text-lines gives a prediction with mostly devanagari characters (as expected)
?ईउऊऋऋलृलयपेओऔअअःकखगघऊचखजकीटठडषणतथदधनयफबभमयरसवशषसःअआ

So I think we can use this, the automatically orient devanagari text-lines.
What do you think? Please make a precise implementation. And you make also test if it is working as intended on the below dataset which has multiple curved and circular lines:
C:\Users\intro\Documents\Projects\gnn-synthetic-layout-historical\app\input_manuscripts\circle_testing

For an open curved line, the fallback instead uses its endpoints: left-to-right when horizontally dominant, or top-to-bottom when vertically dominant, at [geometry.py (line 279)](/C:/Users/intro/Documents/Projects/gnn-synthetic-layout-historical/app/recognition/line_segmentation/geometry.py:279). -->


DO NOT FINETUNE ON SINGLE NODE IMAGES.

##############

<!-- implementation slices
36 - 43 - Page 10 
80 - 85 - Page 17
101 - 105 - Page 22
105 - 110 - Page 23
112 - 113 - Page 24
114 - 116 - Page 25
123 - 126 - Page 28
126 - 131 - Page 29
135 - 141 - page 31
143 - 147 - page 33 (incomplete) -->


