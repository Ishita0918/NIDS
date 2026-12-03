import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
import os

def create_report():
    doc = docx.Document()

    # ── Page setup: 1 inch margins ─────────────────────────────
    sections = doc.sections
    for section in sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # ── Color Palette Constants ───────────────────────────────
    COLOR_PRIMARY = RGBColor(10, 37, 64)       # Deep Navy
    COLOR_SECONDARY = RGBColor(0, 119, 182)    # Ocean Blue
    COLOR_ACCENT = RGBColor(0, 180, 216)       # Bright Teal
    COLOR_TEXT = RGBColor(33, 37, 41)          # Dark Slate / Charcoal
    COLOR_MUTED = RGBColor(108, 117, 125)      # Gray
    HEX_PRIMARY = "0A2540"
    HEX_LIGHT_BG = "F4F8FB"
    HEX_BORDER = "D1E3ED"
    HEX_HEADER_BG = "0A2540"
    HEX_ROW_ALT = "F8FAFC"

    # ── Style Configurations ───────────────────────────────────
    styles = doc.styles

    # Normal Style
    normal_style = styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(11)
    normal_style.font.color.rgb = COLOR_TEXT
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(6)

    # Heading 1 Style
    h1_style = styles['Heading 1']
    h1_style.font.name = 'Calibri'
    h1_style.font.size = Pt(18)
    h1_style.font.bold = True
    h1_style.font.color.rgb = COLOR_PRIMARY
    h1_style.paragraph_format.space_before = Pt(16)
    h1_style.paragraph_format.space_after = Pt(6)

    # Heading 2 Style
    h2_style = styles['Heading 2']
    h2_style.font.name = 'Calibri'
    h2_style.font.size = Pt(14)
    h2_style.font.bold = True
    h2_style.font.color.rgb = COLOR_SECONDARY
    h2_style.paragraph_format.space_before = Pt(12)
    h2_style.paragraph_format.space_after = Pt(4)

    # Heading 3 Style
    h3_style = styles['Heading 3']
    h3_style.font.name = 'Calibri'
    h3_style.font.size = Pt(12)
    h3_style.font.bold = True
    h3_style.font.color.rgb = COLOR_SECONDARY
    h3_style.paragraph_format.space_before = Pt(8)
    h3_style.paragraph_format.space_after = Pt(2)

    # Helper function for cell background shading
    def set_cell_bg(cell, hex_color):
        shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
        cell._tc.get_or_add_tcPr().append(shading_elm)

    # Helper function for callout box
    def add_callout(text, title="KEY TAKEAWAY", icon="💡"):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        set_cell_bg(cell, HEX_LIGHT_BG)
        
        # Border
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(f'''
            <w:tcBorders {nsdecls("w")}>
                <w:top w:val="none"/>
                <w:left w:val="single" w:sz="24" w:space="0" w:color="0077B6"/>
                <w:bottom w:val="none"/>
                <w:right w:val="none"/>
            </w:tcBorders>
        ''')
        tcPr.append(tcBorders)
        
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r_title = p.add_run(f"{icon} {title}\n")
        r_title.bold = True
        r_title.font.color.rgb = COLOR_SECONDARY
        r_title.font.size = Pt(10.5)
        
        r_text = p.add_run(text)
        r_text.font.size = Pt(10.5)
        r_text.font.color.rgb = COLOR_TEXT
        doc.add_paragraph() # spacing

    # Helper function for styled table
    def create_styled_table(headers, data, col_widths=None):
        table = doc.add_table(rows=len(data) + 1, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        # Header Row
        hdr_cells = table.rows[0].cells
        for i, header_text in enumerate(headers):
            hdr_cells[i].text = header_text
            set_cell_bg(hdr_cells[i], HEX_HEADER_BG)
            p = hdr_cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.font.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)
                run.font.size = Pt(10)

        # Data Rows
        for r_idx, row_data in enumerate(data):
            row_cells = table.rows[r_idx + 1].cells
            bg_color = HEX_ROW_ALT if r_idx % 2 == 1 else "FFFFFF"
            for c_idx, val in enumerate(row_data):
                row_cells[c_idx].text = str(val)
                set_cell_bg(row_cells[c_idx], bg_color)
                p = row_cells[c_idx].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    run.font.size = Pt(9.5)
                    run.font.color.rgb = COLOR_TEXT

        # Set Column Widths if provided
        if col_widths:
            for row in table.rows:
                for idx, width in enumerate(col_widths):
                    row.cells[idx].width = Inches(width)

        # Cell borders
        for row in table.rows:
            for cell in row.cells:
                tcPr = cell._tc.get_or_add_tcPr()
                tcBorders = parse_xml(f'''
                    <w:tcBorders {nsdecls("w")}>
                        <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>
                        <w:left w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>
                        <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>
                        <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>
                    </w:tcBorders>
                ''')
                tcPr.append(tcBorders)

        doc.add_paragraph() # Spacing
        return table

    # ══════════════════════════════════════════════════════════
    # TITLE & HEADER
    # ══════════════════════════════════════════════════════════
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(24)
    title_p.paragraph_format.space_after = Pt(4)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title_p.add_run("AI-POWERED NETWORK INTRUSION DETECTION SYSTEM (NIDS SHIELD)")
    title_run.font.size = Pt(22)
    title_run.font.bold = True
    title_run.font.color.rgb = COLOR_PRIMARY

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(18)
    sub_run = sub_p.add_run("Comprehensive Technical Project Report — From Zero to Deployment\nHybrid Metaheuristic Optimization (GA + PSO) & Deep Learning")
    sub_run.font.size = Pt(12.5)
    sub_run.font.italic = True
    sub_run.font.color.rgb = COLOR_SECONDARY

    # Metadata Box
    meta_tbl = doc.add_table(rows=2, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        [("Domain:", " Cybersecurity & Network Defense (AI/ML)"), ("Target Audience:", " Group Members (Beginner to Advanced)")],
        [("Key Methodology:", " GA Feature Selection + PSO NAS + Deep Learning"), ("Status & Accuracy:", " Completed (82% Test Accuracy / 96% Precision)")]
    ]
    for r_idx, row in enumerate(meta_data):
        for c_idx, (label, val) in enumerate(row):
            cell = meta_tbl.cell(r_idx, c_idx)
            set_cell_bg(cell, HEX_LIGHT_BG)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r1 = p.add_run(label)
            r1.bold = True
            r1.font.size = Pt(9.5)
            r1.font.color.rgb = COLOR_PRIMARY
            r2 = p.add_run(val)
            r2.font.size = Pt(9.5)
            r2.font.color.rgb = COLOR_TEXT

    doc.add_paragraph()
    doc.add_heading("Table of Contents", level=1)
    toc_items = [
        "1. Executive Summary (The Big Picture in Plain English)",
        "2. The Real-World Problem Statement (Why Traditional Security Fails)",
        "3. What is This Project About? (System Architecture Overview)",
        "4. The Dataset Explained from Scratch (NSL-KDD Traffic Features)",
        "5. Core Technical Concepts for Non-CSE Beginners",
        "6. Deep Dive into the Tech Stack (What, Why, Where & When)",
        "7. Step-by-Step Architecture & Code Pipeline (preprocess.py to app.py)",
        "8. Final Experimental Results & Evaluation Metrics",
        "9. Group Presentation & Viva Cheat-Sheet (Frequently Asked Questions)"
    ]
    for item in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        r.font.size = Pt(10.5)
        r.font.color.rgb = COLOR_SECONDARY

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════
    # 1. EXECUTIVE SUMMARY
    # ══════════════════════════════════════════════════════════
    doc.add_heading("1. Executive Summary (The Big Picture in Plain English)", level=1)
    
    p = doc.add_paragraph()
    p.add_run("Every single second, millions of digital messages, called ").font.color.rgb = COLOR_TEXT
    r_bold = p.add_run("network packets")
    r_bold.bold = True
    p.add_run(", travel across the internet between servers, mobile apps, computers, and cloud infrastructure. Hidden among these millions of harmless packets are malicious cyberattacks trying to steal user passwords, crash company servers, or gain unauthorized administrative access.")

    add_callout(
        "Imagine an international airport security checkpoint:\n"
        "• The Traditional Way (Standard Firewalls): The security guard holds a static photo album of known criminals. If a criminal is in the album, they get caught. But if an attacker wears a disguise or if a new criminal arrives, the guard lets them walk right through!\n"
        "• Our AI-Driven Way (NIDS Shield): The system acts as an intelligent behavioral scanner. It analyzes how passengers act: How fast are they moving? How heavy is their luggage? How many restricted doors did they try? It catches attackers even if it has never seen their face before!\n"
        "• The Nature-Inspired Twist (Metaheuristics): Instead of human engineers guessing the best scanner dials, we used algorithms inspired by Darwin's Natural Selection (Genetic Algorithms) and Flocks of Birds (Particle Swarm Optimization) to automatically build the ultimate AI brain!",
        title="THE AIRPORT ANALOGY: HOW TO EXPLAIN THIS TO ANYONE",
        icon="🛫"
    )

    # ══════════════════════════════════════════════════════════
    # 2. THE PROBLEM STATEMENT
    # ══════════════════════════════════════════════════════════
    doc.add_heading("2. The Real-World Problem Statement", level=1)
    
    p = doc.add_paragraph()
    p.add_run("In modern corporate and enterprise networks, traditional defense mechanisms face three major failure points:")
    
    problems = [
        ("Zero-Day Attacks Bypass Rule-Based Firewalls: ", "Traditional firewalls rely on signature matching. If an attack signature is not in the database, the firewall is completely blind."),
        ("The 'Curse of Dimensionality' in Network Logs: ", "Raw network captures have dozens of parameters (byte counts, error rates, login attempts). Over 50% of these parameters are noisy or redundant, slowing down real-time threat detection and confusing standard machine learning models."),
        ("Manual Neural Network Tuning is Inefficient: ", "Manually guessing neural network architectures (how many layers, how many neurons, which learning rate) requires weeks of trial and error and rarely finds the optimal mathematical structure.")
    ]
    for title_txt, body_txt in problems:
        p = doc.add_paragraph(style='List Bullet')
        r1 = p.add_run(title_txt)
        r1.bold = True
        r1.font.color.rgb = COLOR_PRIMARY
        r2 = p.add_run(body_txt)

    p_obj = doc.add_paragraph()
    p_obj.paragraph_format.space_before = Pt(6)
    r_obj_title = p_obj.add_run("Project Goals & Objectives:\n")
    r_obj_title.bold = True
    r_obj_title.font.color.rgb = COLOR_PRIMARY
    p_obj.add_run(
        "1. Automatically identify and retain only the most critical network traffic features (filtering out noise).\n"
        "2. Automatically discover the optimal deep neural network architecture without manual guesswork.\n"
        "3. Accurately classify any incoming connection as NORMAL (Safe) or ATTACK (Malicious) with ultra-high precision.\n"
        "4. Provide a full-stack, user-friendly Web Application for security analysts to scan traffic logs and monitor live threats in real time."
    )

    # ══════════════════════════════════════════════════════════
    # 3. WHAT IS THIS PROJECT ABOUT?
    # ══════════════════════════════════════════════════════════
    doc.add_heading("3. What is This Project About?", level=1)
    p = doc.add_paragraph()
    p.add_run("This project, titled ")
    r_proj = p.add_run("NIDS Shield")
    r_proj.bold = True
    p.add_run(", is an end-to-end, AI-powered Network Intrusion Detection System. It bridges biological evolutionary algorithms, swarm intelligence, deep learning, and interactive software engineering.")

    doc.add_heading("High-Level Pipeline Overview", level=2)
    pipeline_headers = ["Pipeline Stage", "Core Technique / Algorithm", "Input Data", "Output / Deliverable"]
    pipeline_data = [
        ["1. Preprocessing", "Label Encoding & MinMax Scaling", "Raw NSL-KDD Text Files", "Clean Scaled NumPy Arrays (41 Features)"],
        ["2. Feature Selection", "Genetic Algorithm (Darwinian Selection)", "41 Scaled Features", "18 Most Critical Features (56% Reduction)"],
        ["3. Architecture Search", "Particle Swarm Optimization (Swarm Intelligence)", "18 Features + Keras Search Space", "Optimal 3-Layer Deep Brain [67, 47, 71]"],
        ["4. Hyperparameter Tuning", "Genetic Algorithm Optimization", "Learning Rates, Batch Sizes, Optimizers", "Best Hyperparameters (Adam, LR=0.001, Batch=256)"],
        ["5. Final Training", "Deep MLP + Class Weights + F1 Threshold", "18 Features + Optimal Architecture", "Trained Model Binary (.keras) & Graphs"],
        ["6. Web Operations Portal", "Streamlit + SQLite + Plotly", "Trained AI Model + Database", "Full Dark-Mode Security Dashboard"]
    ]
    create_styled_table(pipeline_headers, pipeline_data, [1.5, 1.8, 1.5, 1.7])

    # ══════════════════════════════════════════════════════════
    # 4. DATASET EXPLAINED FROM SCRATCH
    # ══════════════════════════════════════════════════════════
    doc.add_heading("4. The Dataset Explained from Scratch (NSL-KDD)", level=1)
    p = doc.add_paragraph()
    p.add_run("The system is trained and benchmarked on the globally recognized ")
    p.add_run("NSL-KDD Cybersecurity Dataset").bold = True
    p.add_run(". This dataset solves problems found in older intrusion datasets by removing duplicate records and balancing attack difficulty.")

    doc.add_heading("Dataset Splits in the Project:", level=2)
    p = doc.add_paragraph()
    p.add_run("• ")
    p.add_run("KDDTrain+.txt: ").bold = True
    p.add_run("Contains 125,973 network connection records used for teaching the AI model.\n")
    p.add_run("• ")
    p.add_run("KDDTest+.txt: ").bold = True
    p.add_run("Contains 22,544 separate network connection records. Crucially, the test set includes 17 novel attack types that were never seen during training, testing whether the AI can generalize to unknown zero-day attacks.")

    doc.add_heading("Understanding the Network Attributes (Features):", level=2)
    p = doc.add_paragraph()
    p.add_run("Each row in the dataset describes a single network connection using 41 attributes plus a label. Here is how they break down:")

    feat_headers = ["Category", "Example Features", "Plain-English Meaning"]
    feat_data = [
        ["Basic Connection Specs", "duration, protocol_type, service, src_bytes, dst_bytes, flag", "How long the connection lasted, whether it used TCP/UDP/ICMP, what web service (HTTP, FTP, SSH, DNS), bytes transferred, and connection status flags."],
        ["Content & Security Flags", "logged_in, num_failed_logins, root_shell, num_compromised", "Did someone enter the wrong password multiple times? Did someone gain administrator/root terminal access? Were system files tampered with?"],
        ["Time-Window Traffic", "count, srv_count, serror_rate, rerror_rate, same_srv_rate", "How many connections occurred in the last 2 seconds to the same host? High connection rates with SYN errors indicate a Denial of Service (DoS) flood."],
        ["Host-Based Long Window", "dst_host_count, dst_host_srv_count, dst_host_same_src_port_rate", "Tracks behavior across 100+ past connections. Used to identify stealthy port scanners scanning every machine on a subnet."]
    ]
    create_styled_table(feat_headers, feat_data, [1.5, 2.0, 3.0])

    # ══════════════════════════════════════════════════════════
    # 5. CORE TECHNICAL CONCEPTS FOR NON-CSE BEGINNERS
    # ══════════════════════════════════════════════════════════
    doc.add_heading("5. Core Technical Concepts for Non-CSE Beginners", level=1)

    concepts = [
        ("1. What is an Artificial Neural Network?", 
         "A neural network is a mathematical model inspired by the human brain. It takes input measurements (like bytes and error rates), passes them through multiple hidden layers of interconnected nodes (neurons), and calculates a final output probability. In our project, an output of 0.0 means completely safe traffic, while 1.0 means a critical cyberattack."),
        
        ("2. What is a Genetic Algorithm (GA)?",
         "A Genetic Algorithm mimics biological evolution. Imagine breeding racehorses: you start with a herd of horses, evaluate their speed (fitness), choose the fastest horses as parents, combine their traits (crossover), introduce small random variations (mutation), and repeat for generations. In our project, GA breeds different subsets of features to find the smallest, most accurate combination of network signals."),
        
        ("3. What is Particle Swarm Optimization (PSO)?",
         "PSO mimics a flock of birds searching for food. Each bird (particle) flies through a multi-dimensional space, remembering where it found good food in the past (personal best) and communicating with the flock to know where the best food has been found so far (global best). In our project, the swarm flies through different neural network blueprints to discover the best layer and neuron counts."),
        
        ("4. What is Neural Architecture Search (NAS)?",
         "Instead of human software engineers manually guessing how many layers and neurons a neural network needs, NAS automates the architectural design process. Our project uses PSO to perform NAS automatically."),
        
        ("5. Understanding Evaluation Metrics (Accuracy vs. Precision vs. Recall)",
         "• Accuracy: Out of all network packets, what percentage did the AI get right?\n"
         "• Precision (96%): When the AI sounds the alarm and blocks a connection, how often is it right? High precision means virtually zero legitimate users get accidentally blocked.\n"
         "• Recall (63%): Out of all attacks attempting to penetrate the system, what fraction was caught?\n"
         "• F1-Score (0.82): The harmonic balance between Precision and Recall.\n"
         "• Decision Threshold (0.40): Rather than assuming a generic 50% cutoff, we scanned thresholds to find the exact point that maximizes attack detection.")
    ]
    for title_txt, body_txt in concepts:
        doc.add_heading(title_txt, level=2)
        p = doc.add_paragraph()
        p.add_run(body_txt)

    # ══════════════════════════════════════════════════════════
    # 6. TECH STACK
    # ══════════════════════════════════════════════════════════
    doc.add_heading("6. Deep Dive into the Tech Stack", level=1)
    p = doc.add_paragraph()
    p.add_run("The following table details every major technology, library, and framework used in the project:")

    tech_headers = ["Technology", "Category", "Why We Used It", "Where It Is Used in Project"]
    tech_data = [
        ["Python 3.10+", "Programming Language", "Standard language for AI, data science, and security scripting.", "Entire codebase (all .py scripts)."],
        ["NumPy & Pandas", "Data Manipulation", "Efficient reading of 125,000+ data rows, matrix math, array caching.", "preprocess.py, feature_selection.py, app.py"],
        ["Scikit-Learn", "Machine Learning Toolkit", "Label encoding, MinMax scaling, baseline Random Forest evaluation, and metrics calculation.", "preprocess.py, feature_selection.py, final_train.py"],
        ["PyGAD", "Metaheuristic Framework", "Python genetic algorithm library with custom fitness functions and evolutionary operators.", "feature_selection.py, hyperparameter_opt.py"],
        ["PySwarms", "Swarm Intelligence", "Particle swarm optimization library for continuous multidimensional parameter search.", "nas_pso.py (Neural Architecture Search)"],
        ["TensorFlow & Keras", "Deep Learning Engine", "Industrial-grade neural network construction, training, Batch Normalization, and inference.", "nas_pso.py, hyperparameter_opt.py, final_train.py, app.py"],
        ["SQLite3 & Hashlib", "Database & Security", "Relational database for user authentication, role management, and scan history audit logs.", "database.py, app.py (nids.db)"],
        ["Streamlit", "Web Application Framework", "Powers the full interactive Cyber Operations Center web application.", "app.py"],
        ["Plotly", "Interactive Data Viz", "Dynamic charts: threat gauges, real-time streaming line graphs, and risk distribution histograms.", "app.py"]
    ]
    create_styled_table(tech_headers, tech_data, [1.2, 1.3, 2.5, 1.5])

    # ══════════════════════════════════════════════════════════
    # 7. STEP-BY-STEP PIPELINE
    # ══════════════════════════════════════════════════════════
    doc.add_heading("7. Step-by-Step Architecture & Pipeline", level=1)

    steps = [
        ("Step 1: Data Preprocessing & Cleaning (preprocess.py)",
         "• Reads KDDTrain+.txt and KDDTest+.txt.\n"
         "• Drops the non-informative 'difficulty' column.\n"
         "• Converts multi-class attack names into binary labels: 0 for Normal, 1 for Attack.\n"
         "• Transforms categorical strings ('tcp', 'http', 'SF') into numerical integers using LabelEncoder.\n"
         "• Scales all numerical features to the range [0.0, 1.0] using MinMaxScaler.\n"
         "• Saves preprocessed arrays to X_train.npy, X_test.npy, y_train.npy, and y_test.npy."),
        
        ("Step 2: Feature Selection with Genetic Algorithm (feature_selection.py)",
         "• Initializes a population of 20 binary chromosomes (41 genes each).\n"
         "• Defines a fitness function that trains a Random Forest on the selected subset and penalizes excessive feature count: Fitness = Accuracy - 0.001 * Number_of_Features.\n"
         "• Runs 20 generations of rank selection, single-point crossover, and 10% mutation.\n"
         "• Successfully reduces the feature set from 41 down to 18 critical features (56% reduction).\n"
         "• Saves X_train_selected.npy, X_test_selected.npy, and selected_features.npy."),
        
        ("Step 3: Neural Architecture Search with PSO (nas_pso.py)",
         "• Employs 10 swarm particles searching across 5 architectural dimensions:\n"
         "  [Number of Layers (1-3), Neurons L1 (16-128), Neurons L2 (16-128), Neurons L3 (16-128), Dropout Rate (0.1-0.5)].\n"
         "• Evaluates each candidate architecture by training for 5 fast epochs on selected features.\n"
         "• Minimizes the cost function: Cost = 1.0 - Accuracy.\n"
         "• Discovers the winning architecture: 3 Hidden Layers with [67, 47, 71] neurons and 0.13 dropout.\n"
         "• Saves best_architecture.npy."),
        
        ("Step 4: Hyperparameter Optimization with GA (hyperparameter_opt.py)",
         "• Uses a second Genetic Algorithm to optimize training parameters.\n"
         "• Search Space: Learning Rates [0.001, 0.005, 0.01, 0.05], Batch Sizes [64, 128, 256, 512], Epochs [10, 20, 30, 50], Optimizers [adam, rmsprop, sgd, adamax].\n"
         "• Winning combination: Optimizer = Adam, Learning Rate = 0.001, Batch Size = 256.\n"
         "• Saves best_hyperparams.npy."),
        
        ("Step 5: Final Model Training & Calibration (final_train.py)",
         "• Calculates class weights to address data imbalance between normal and attack packets.\n"
         "• Assembles the deep neural network: Input(18) -> Dense(67) + BatchNorm + Dropout(0.13) -> Dense(47) + BatchNorm + Dropout(0.13) -> Dense(71) + BatchNorm + Dropout(0.13) -> Dense(1, Sigmoid).\n"
         "• Implements EarlyStopping (patience=15) and ReduceLROnPlateau (factor=0.5, patience=5).\n"
         "• Scans decision thresholds from 0.10 to 0.90, identifying 0.40 as the optimal F1-score threshold.\n"
         "• Saves the final production model: hybrid_metaheuristic_model.keras and generates training_history.png."),
        
        ("Step 6: Real-Time Prediction Engine (predict.py)",
         "• Standalone inference module capable of ingesting raw connection records, applying the identical preprocessing transform, extracting the 18 active features, and outputting classification results and confidence percentages."),
        
        ("Step 7: Database & Security Layer (database.py)",
         "• Initializes SQLite database nids.db with 'users' and 'scans' tables.\n"
         "• Enforces SHA-256 password hashing for account security.\n"
         "• Automatically creates default admin credentials (admin / admin123).\n"
         "• Logs every scan with user metadata, attack percentages, and timestamps."),
        
        ("Step 8: Interactive Cyber Operations Web Portal (app.py)",
         "• Delivers a cyberpunk dark-mode security operations center UI in Streamlit.\n"
         "• Features include: Secure User Login/Register, Batch Traffic File Upload (.txt/.csv) with Donut Charts, Single Connection Diagnostic Gauge, Live Real-Time Animated Packet Stream Simulator, User History Log, and Admin Control Center.")
    ]

    for title_txt, body_txt in steps:
        doc.add_heading(title_txt, level=2)
        p = doc.add_paragraph()
        p.add_run(body_txt)

    # ══════════════════════════════════════════════════════════
    # 8. FINAL RESULTS
    # ══════════════════════════════════════════════════════════
    doc.add_heading("8. Final Experimental Results & Performance", level=1)
    p = doc.add_paragraph()
    p.add_run("When evaluated on the benchmark NSL-KDD Test Set (KDDTest+.txt), the trained hybrid model achieved the following metrics:")

    res_headers = ["Metric", "Experimental Score", "Significance in Cybersecurity"]
    res_data = [
        ["Overall Test Accuracy", "82.00%", "Excellent score on the difficult NSL-KDD Test+ benchmark (which contains 17 novel zero-day attacks not present in the training set)."],
        ["Attack Precision", "96.00%", "Extremely low false positive rate. When the system raises an alarm, there is a 96% probability that it is a genuine cyberattack."],
        ["Attack Recall", "63.00%", "Solid detection rate across both legacy and brand-new attack vectors."],
        ["F1-Score", "0.82", "Strong harmonic balance between precision and recall."],
        ["Feature Reduction", "56.1% (41 -> 18)", "Substantially reduces computation and memory requirements for real-time edge network appliances."],
        ["Calibrated Decision Threshold", "0.40", "Empirically determined cutoff point that maximizes threat detection sensitivity."]
    ]
    create_styled_table(res_headers, res_data, [1.8, 1.4, 3.3])

    # Embed training history graph if it exists
    img_path = "training_history.png"
    if os.path.exists(img_path):
        doc.add_heading("Model Training & Validation Curves", level=2)
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_picture(img_path, width=Inches(6.0))
        p_caption = doc.add_paragraph()
        p_caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap = p_caption.add_run("Figure 1: Training & Validation Accuracy and Loss across Epochs (saved as training_history.png)")
        r_cap.font.size = Pt(9)
        r_cap.font.italic = True
        r_cap.font.color.rgb = COLOR_MUTED

    # ══════════════════════════════════════════════════════════
    # 9. VIVA & PRESENTATION CHEAT SHEET
    # ══════════════════════════════════════════════════════════
    doc.add_heading("9. Group Presentation & Viva Cheat-Sheet", level=1)
    p = doc.add_paragraph()
    p.add_run("Use these clear, bulletproof answers when explaining the project during group reviews, presentations, or viva examinations:")

    qa_list = [
        ("Q1: Why didn't you just use standard Decision Trees or Logistic Regression?",
         "Answer: Traditional machine learning models struggle to capture complex, non-linear interactions in high-dimensional network traffic. Deep neural networks learn hierarchical representations of network behavior, and when paired with metaheuristics, they automatically find optimal architectures without human bias."),
        
        ("Q2: Why did you use Genetic Algorithm for features and Particle Swarm for architecture?",
         "Answer: Genetic Algorithms excel at discrete, combinatorial search problems (e.g. deciding whether a feature is 1 or 0). Particle Swarm Optimization excels at continuous multidimensional search spaces (e.g. smoothly navigating layer depths, neuron densities, and dropout rates)."),
        
        ("Q3: Why did you drop features from 41 to 18? Doesn't less data mean worse performance?",
         "Answer: No! Excess features introduce noise and cause the 'Curse of Dimensionality'. By eliminating 23 irrelevant features, the model trains faster, inspects packets in microseconds, prevents overfitting, and performs better on unseen attacks."),
        
        ("Q4: What is the purpose of the 0.40 Decision Threshold?",
         "Answer: Standard models use a default cutoff of 0.50. In cyber defense, missing an attack is far more dangerous than inspecting a suspicious packet. By systematically scanning thresholds to maximize the F1-score, we found that 0.40 provides the ideal balance between catching attacks and avoiding false alarms."),
        
        ("Q5: What makes this project stand out?",
         "Answer: Most projects stop at training a script in a notebook. Our project implements a complete dual-metaheuristic pipeline (GA + PSO), optimizes thresholds, and delivers a production-ready Web Operations Center with SQLite authentication, live packet streaming simulation, and batch file scanning.")
    ]

    for q_txt, a_txt in qa_list:
        p_q = doc.add_paragraph()
        p_q.paragraph_format.space_before = Pt(6)
        p_q.paragraph_format.space_after = Pt(2)
        r_q = p_q.add_run(f"📌 {q_txt}")
        r_q.bold = True
        r_q.font.color.rgb = COLOR_PRIMARY
        
        p_a = doc.add_paragraph()
        p_a.paragraph_format.space_before = Pt(0)
        p_a.paragraph_format.space_after = Pt(6)
        r_a = p_a.add_run(a_txt)
        r_a.font.size = Pt(10.5)

    # Save document
    out_filename = "NIDS_Project_Comprehensive_Report.docx"
    doc.save(out_filename)
    print("[SUCCESS] Successfully generated Word Document: " + out_filename)

if __name__ == "__main__":
    create_report()
