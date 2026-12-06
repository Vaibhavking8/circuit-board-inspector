# AI Collaboration Log

## Purpose

This document records the high-impact decisions made during the development of BoardInspect. It explains how AI suggestions informed the design and how they were evaluated against the task requirements and the research documented in `RESEARCH.md`. AI recommendations were treated as proposals; the final decisions and rationale below are the project owner's.

## Key decisions

### 1. Reference-based classical computer vision instead of a trained detector

**AI suggested:** Build a reference-based pipeline that aligns each inspection image with the good-board reference, extracts the user-annotated regions, and compares each region. A trained object detector such as YOLO was also considered.

**I decided:** Use a reference-based computer-vision approach with OpenCV rather than training a deep-learning detector.

**Why:** The task provides no labelled training dataset, and users identify the parts on a single good-board image during setup. The application only needs to check the presence or absence of those known parts, not detect arbitrary objects or general defects. A reference-based pipeline directly matches this workflow and avoids depending on a detector trained on data that the task does not provide.

**Evidence:** `RESEARCH.md`, **Section 1 – Problem restated**, defines the task as presence/absence checking at known, user-defined locations rather than open-ended defect detection. The reference-based workflow follows directly from that problem definition. Section 4.3 is not cited here because the research document does not contain a corresponding detector-comparison section.

### 2. Constrained image alignment with a feature-based fallback

**AI suggested:** Align each inspection image to the reference using ECC or feature-based alignment with ORB and a homography.

**I decided:** Use ECC with a Euclidean transformation first, fall back to ECC affine alignment, and use ORB-based alignment as a fallback where necessary. Homography is reserved for cases where testing demonstrates meaningful perspective tilt.

**Why:** The task describes images captured by a fixed camera from the same viewpoint. Expected differences are mainly small shifts and rotations, with some variation in lighting and noise. Starting with a simpler transformation limits unnecessary geometric distortion. A homography is more flexible, but that flexibility can over-fit repetitive board texture and distort a component region, potentially creating false missing-part alerts.

**Evidence:** `RESEARCH.md`, **Sections 2.1–2.3**, compare transformation models by degrees of freedom, describe the Euclidean-to-Affine ECC cascade, and explain the limited role of ORB. Section 2.2 also specifies transform-validation safeguards for excessive rotation, translation, and degenerate warps. The document explicitly labels the risk of homography over-fitting and the planned alignment comparison as experimental, so these are design rationales to validate rather than established performance results.

### 3. Padded search windows for part comparison

**AI suggested:** Extract the corresponding region for each annotated part and compare it with the reference region.

**I decided:** Compare each reference crop within a padded search window in the inspection image, using template matching to select the best match.

**Why:** Small alignment errors can remain even after image registration. Comparing only the exact annotated rectangle could therefore compare slightly different pixels and produce false alarms on complete boards. A padded search window allows limited positional variation while keeping the comparison focused on the annotated part.

**Evidence:** `RESEARCH.md`, **Section 3.1 – Template match (`TM_CCOEFF_NORMED`)**, describes sliding the reference crop over a padded search window and taking the peak score. It also explains that mean subtraction makes the normalised correlation score less sensitive to overall brightness shifts than raw cross-correlation. The brightness-shift comparison is marked as an experiment, not a proven result.

### 4. Per-part calibration rather than one global threshold

**AI suggested:** Use calibrated thresholds in the decision stage to determine whether each component is present or missing.

**I decided:** Calibrate a separate threshold for each annotated part using synthetic variations generated from the reference image.

**Why:** Different components have different sizes, shapes, textures, and visual score ranges. A single global threshold may work for a large IC but fail for a small resistor. Synthetic variations such as small shifts, brightness changes, noise, and blur provide examples of how a present component may appear without requiring a separately labelled inspection dataset. Using an absent-part proxy provides a comparison distribution, while acknowledging that a simulated absence may not perfectly represent a real missing component.

**Evidence:** `RESEARCH.md`, **Sections 4.1–4.2 and 5**, describe the calibration process: augmented reference crops form the present distribution; inpainted crops form an absent proxy; and the threshold is placed at the midpoint of the two distributions. Section 4.2 explicitly notes that inpainting is not guaranteed to match a real absent-part image and that overlapping distributions require conservative decisions. This limitation is retained rather than presenting synthetic calibration as equivalent to calibration on real labelled data.

### 5. A lightweight comparison pipeline instead of an overcomplicated feature stack

**AI suggested:** Combine several image-comparison methods, including SSIM, absolute image difference, edge analysis, and component-specific features.

**I decided:** Start with template-matching scores and edge similarity, and introduce additional signals such as SSIM only if evaluation shows they are needed.

**Why:** The goal is to determine whether a known component is present, so the comparison should focus on visual structure that distinguishes the component from the board beneath it. Missing a component may change its characteristic edges and local appearance. Starting with a small set of interpretable signals keeps the decision process easier to tune and explain, while leaving room to add complexity if test results justify it.

**Evidence:** `RESEARCH.md`, **Sections 3.1–3.3**, explain the role of normalised template matching, the proposed edge/gradient signal, and why SSIM is excluded from the default pipeline. Section 3.3 cites the extra `scikit-image` dependency and the limitations of SSIM on small component crops. The document reports a pilot comparison with no measurable F1 improvement from adding SSIM, but this finding is explicitly marked experimental and should be interpreted in that context.

### 6. Fully offline operation and controlled test data

**AI suggested:** Build a small controlled dataset using a real reference image and modified versions that simulate missing components and normal image variation. Public PCB datasets were suggested as research resources.

**I decided:** Keep runtime assets and processing local, and create controlled test images from a reference board so that the camera view remains consistent. Public datasets are research resources, not automatically treated as drop-in datasets for this missing-component task.

**Why:** The task explicitly prohibits internet access and hosted services at runtime and requires inspection images to use the same camera position and view as the reference. Generating controlled variants from one reference image preserves that viewpoint and makes it possible to test missing-part cases and ordinary image variation. Dataset relevance also matters: datasets created for trace defects or broader anomaly detection may not directly represent the specific task of removing named components from a fixed-view board.

**Evidence:** `RESEARCH.md`, **Section 1 – Problem restated**, records the fixed-camera, reference-image workflow. **Section 5 – Calibration: synthetic augmentation and inpainting** describes generating present variations and an absent-part proxy from the reference crop. **Section 7 – Dependencies justified** lists the local application dependencies and excludes unnecessary services and storage components. These sections support the local, reference-based approach; the research document does not provide a separate, detailed offline-runtime test report, so offline compliance should also be demonstrated by the implementation and its tests.

### 7. Custom browser interface instead of Streamlit

**AI suggested:** Use Streamlit to build the local application quickly, including its drawing-canvas component for annotating parts.

**I decided:** Use a small Python web application with FastAPI and a single HTML/CSS/JavaScript interface, including a canvas for drawing and naming part regions. No frontend framework or build step is required.

**Why:** The core user interaction is drawing and naming regions on a reference image, followed by viewing aligned result overlays and clear Present/Missing/OK feedback. These interactions need precise control over canvas rendering, coordinate mapping, hit-testing, and overlays. A custom interface also provides control over the visual design, which is part of the evaluation. Keeping the frontend lightweight avoids unnecessary framework and build dependencies.

**Evidence:** `RESEARCH.md`, **Section 4.4 – Why not Streamlit**, compares Streamlit's drawable-canvas component with a custom FastAPI and HTML/JavaScript canvas interface. The comparison covers annotation flow, styling, background-image stability, coordinate mapping, telemetry, and demo risk. **Section 7 – Dependencies justified** lists FastAPI and Uvicorn as the backend dependencies. The choice is therefore based on the specific annotation and inspection interactions, not simply a preference for a particular framework.

### 8. Three-state inspection results instead of a binary answer

**AI suggested:** Include an Uncertain outcome for cases where the comparison score is close to the decision threshold or the system cannot make a reliable determination.

**I decided:** Report each part as `Present`, `Missing`, or `Uncertain`.

**Why:** A binary result can make borderline comparisons appear definitive. The Uncertain state allows the application to communicate when the available visual evidence is insufficient, rather than incorrectly reporting a part as present or missing. This is important in an inspection workflow where false confidence can be more misleading than explicitly flagging an inconclusive result.

**Evidence:** `RESEARCH.md`, **Section 4.1 – Z-score margin and threshold placement**, describes an uncertainty band around the calibrated threshold and shows scores inside that band as amber in the UI. **Section 4.2 – Why this is conservative** explains the limitations of the inpainted absent-part proxy and the conservative treatment of ambiguous scores. These sections support the rationale for an uncertain outcome; the explicit three-state result labels are part of the application decision recorded in this collaboration log.

## How AI input was evaluated

AI tools were used to explore possible architectures, image-alignment methods, comparison techniques, UI options, and test-data strategies. Suggestions were checked against the task constraints and the research documented in `RESEARCH.md`.
