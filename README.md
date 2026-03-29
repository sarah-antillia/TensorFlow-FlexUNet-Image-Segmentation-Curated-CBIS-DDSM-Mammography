<h2>TensorFlow-FlexUNet-Image-Segmentation-Curated-CBIS-DDSM-Mammography (2026/03/29)</h2>
Sarah T. Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Curated-CBIS-DDSM-Mammography</b> 

 based on 
our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>), and a 512x512 pixels downscaled PNG
 <a href="https://drive.google.com/file/d/14DB-rQC9OTFsVJQN46VTLDEf1X7zHVdy/view?usp=sharing">
Augmented-Curated-CBIS-DDSM-Mammography-ImageMask-Dataset.zip</a> 
(<a href="">
CC BY-SA 4.0
</a>), which was derived by us from <br><br>
<a href="https://www.kaggle.com/datasets/dynemiesizumaki/cbis-ddsmpng">
Curated CBIS-DDSM Mammography (CLAHE Enhanced)
</a> on the kaggle.com
<br><br>
<hr>
<b>Actual Image Segmentation for Curated-CBIS-DDSM-Mammography Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the 
ground truth masks.
<br><br>
<b> class_color_map = {Benign:green,  Malignant:red }</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10009.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10009.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10009.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10404.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10404.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10404.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10412.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10412.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10412.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was taken from <br><br>
<a href="https://www.kaggle.com/datasets/dynemiesizumaki/cbis-ddsmpng">
Curated CBIS-DDSM Mammography (CLAHE Enhanced)
</a> on the kaggle.com
<br><br>
The following explanation was taken from the above kaggle web site.<br><br>
<b>About Dataset</b><br>
<b>Overview:</b><br>
This is a heavily engineered, image-only, machine-learning-ready version of the standard CBIS-DDSM mammography dataset. 
The notoriously nested and chaotic DICOM folder structures have been completely flattened and cleaned.
<br><br>
<b>Dataset Structure:</b><br>
Organized strictly into BENIGN and MALIGNANT directories. 
Every individual tumor folder contains exactly three synced PNGs:<br>
<ul>
<li>full_image.png (The complete mammogram scan)</li>
<li>roi_cropped.png (The localized tissue crop) </li>
<li>roi_mask.png (The radiologist's ground-truth binary mask)</li>
</ul>
<b>Preprocessing Applied:</b><br>
<ul>
<li><b>Contrast Enhancement:</b><br>
 CLAHE (Contrast Limited Adaptive Histogram Equalization) has been applied to all full_image and roi_cropped files to standardize scanner lighting and highlight microcalcification boundaries.
</li>
<li><b>Mask Preservation:</b> <br>
 All roi_mask files were explicitly excluded from CLAHE and forced into strict binary (0/255) format to ensure clean segmentation mapping.
</li>
<li><b>Data Hygiene: </b> <br>
"Shared breast" tumors (multiple lesions in one scan) have been accurately mapped. All unrecoverable, corrupted, or "ghost" DICOMs from the original dataset have been purged to guarantee 100% PyTorch/TensorFlow DataLoader stability.
</li>
</ul>

<b>License</b><br>
<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">
CC BY-SA 4.0</a>
<br>
<br>
<h3>
<a id="2">
2 Curated-CBIS-DDSM-Mammography ImageMask Dataset
</a>
</h3>
<h3>2.1 Download Augmented-Curated-CBIS-DDSM-Mammography Dataset</h3>
 If you would like to train this Curated-CBIS-DDSM-Mammography Segmentation model by yourself,
 please download the dataset from the google drive our downscaled 
 <a href="https://drive.google.com/file/d/14DB-rQC9OTFsVJQN46VTLDEf1X7zHVdy/view?usp=sharing">
Augmented-Curated-CBIS-DDSM-Mammography-ImageMask-Dataset.zip</a> (<a href="https://interoperable-europe.ec.europa.eu/licence/creative-commons-attribution-40-international-cc-40">
CC BY 4.0
</a>)
, expand the downloaded ImageMaskDataset and put it under <b>./dataset</b> folder to be:
<br>
<pre>
./dataset
└─Curated-CBIS-DDSM-Mammography
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Curated-CBIS-DDSM-Mammography Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/Curated-CBIS-DDSM-Mammography_Statistics.png" width="512" height="auto"><br>
<br><br>
As shown above, the number of images of train and valid datasets is large enough to use for the
 training set of our segmentation model.
<br><br>
<h3>2.2 Derivation of the downscaled augmented dataset</h3>
Since the pixel size of the original <b>full_image.png</b> and <b>roi_mask.png</b> are too large, for exampe 2986x5356 pixels,
we generated a 512x512 pixels downscaled dataset after cropping square regions from all pairs of <b>full_image.png</b> and 
<b>roi_mask.png</b>.
We also used an offline tool <a href="https://github.com/sarah-antillia/Image-Deformation-Tool">
Image-Deformation-Tool</a> to augment the downscaled one. 
<br>
<br>
<h3>2.3 Train Image Mask Samples</h3>
<b>Train_images_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_masks_sample</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/train_masks_sample.png" width="1024" height="auto">
<br>

<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained Curated-CBIS-DDSM-Mammography TensorFlowFlexUNet Model by using the 
<a href="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters = 16 </b> and large <b>base_kernels = (11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large num_layers (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 5
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specifed rgb color map dict for Curated-CBIS-DDSM-Mammography 1+2 classes.<br>
<pre>
[mask]
mask_datatyoe    = "categorized"
mask_file_format = ".png"
;Curated-CBIS-DDSM-Mammography 1+2 classes.
rgb_map = {(0,0,0):0, (0,255,0):1,(255,0,0):2, }
</pre>
<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>
By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
As shown below, early in the model training, the predicted masks from our UNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br> 
<br>
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 27,28,29)</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>

<b>Epoch_change_inference output at ending (epoch 56,57,58)</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>

In this experiment, the training process was stopped at epoch 58 by EarlyStopping callback.<br><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/train_console_output_at_epoch58.png" width="1024" height="auto"><br>
<br>

<a href="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography</b> folder, 
and run the following bat file to evaluate TensorFlowUNet model for Curated-CBIS-DDSM-Mammography.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer_aug.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/evaluate_console_output_at_epoch58.png" width="1024" height="auto">
<br><br>Image-Segmentation-Curated-CBIS-DDSM-Mammography

<a href="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this <b>Curated-CBIS-DDSM-Mammography/test</b> was very low, and dice_coef_multiclass very high as shown below.
<br>
<pre>
categorical_crossentropy,0.0076
dice_coef_multiclass,0.9967
</pre>
<br>
<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography</b> folder, and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowUNet model for Curated-CBIS-DDSM-Mammography.<br>
<pre>
./3.infer.bat
</pre>
This simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer_aug.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks of Curated-CBIS-DDSM-Mammography Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ,
ground truth masks.
<br><br>
<b> class_color_map = {Benign:green,  Malignant:red }</b>
<br><br>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10009.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10009.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10009.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10045.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10045.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10045.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10175.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10175.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10175.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10275.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10275.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10275.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10388.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10388.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10388.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/images/10299.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test/masks/10299.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Curated-CBIS-DDSM-Mammography/mini_test_output/10299.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3
<b>1. Breast-Cancer-Segmentation-Datasets</b><r>
Curated collection of datasets for breast cancer segmentation<br>
pablogiaccaglia<br>
<a href="https://github.com/pablogiaccaglia/Breast-Cancer-Segmentation-Datasets">
https://github.com/pablogiaccaglia/Breast-Cancer-Segmentation-Datasets</a>
<br><br>
<b>2. TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-Mammogram-Mastery </b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-Mammogram-Mastery">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-Mammogram-Mastery
</a>
<br><br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-DMID-Breast-Cancer-Mammography</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-DMID-Breast-Cancer-Mammography">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-DMID-Breast-Cancer-Mammography</a>
<br><br>
<b>4. TensorFlow-FlexUNet-Image-Segmentation-MIAS-Mammogram</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-MIAS-Mammogram">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-MIAS-Mammogram</a>
<br><br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-CDD-CESM-Mammogram</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-CDD-CESM-Mammogram">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-CDD-CESM-Mammogram</a>
<br><br>
<b>6.TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-INbreast</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-INbreast">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Breast-Cancer-INbreast</a>
<br><br>
<b>7. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br>
<br>
