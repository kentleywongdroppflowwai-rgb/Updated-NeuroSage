from pathlib import Path
import math
import json
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from mindwave_analysis import validate_recording, spectral_power, permutation_windows

st.set_page_config(page_title='NeuroSage | EEG Research', page_icon='◉', layout='wide', initial_sidebar_state='collapsed')

st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{color-scheme:dark} .stApp{background:#07141b;color:#edf7f6;font-family:'DM Sans',sans-serif}
.stApp [data-testid="stHeader"]{background:rgba(7,20,27,.95)} .block-container{max-width:1320px;padding-top:2rem;padding-bottom:5rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:#f0faf7!important;letter-spacing:-.035em}h1{font-size:clamp(2.5rem,5vw,4.8rem)!important;line-height:1.05!important}h2{font-size:1.9rem!important}p,li,label,span{color:#c7d9dc}a{color:#91e9d4!important}
.kicker{font-size:.7rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:#82d9c5}.muted{color:#afc8cb;font-size:1rem;line-height:1.7}.topbar{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #26404a;padding-bottom:1rem;margin-bottom:2rem}.brand{font-family:'Space Grotesk',sans-serif;font-weight:700;letter-spacing:-.04em;font-size:1.35rem;color:#edfbf7}.brand b{color:#8ce6cf}.topbadge{font-size:.65rem;letter-spacing:.12em;text-transform:uppercase;color:#b5d5d1;border:1px solid #33565a;border-radius:100px;padding:.45rem .75rem}.card{background:#10232b;border:1px solid #294651;border-radius:18px;padding:1.1rem 1.2rem;margin:.4rem 0 .9rem}.card h4{color:#f0faf7;margin:0 0 .35rem;font-size:1rem}.card p{color:#c0d5d5;line-height:1.55;margin:0;font-size:.92rem}.notice{border-left:3px solid #f3cc81;background:#292a20;color:#f8e6bf;border-radius:5px 12px 12px 5px;padding:.8rem 1rem;margin:1rem 0;line-height:1.5}.notice strong{color:#ffedc6}.line{height:1px;background:#29404a;margin:2rem 0}.metric-card{border:1px solid #2a484e;border-radius:16px;background:#10242b;padding:1rem;min-height:105px}.metric-number{color:#a4edda;font-size:1.7rem;font-weight:700}.metric-label{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;color:#b0c9c9}.metric-sub{font-size:.75rem;color:#bed2d2}.steps{display:flex;gap:8px;flex-wrap:wrap}.pill{padding:6px 10px;border:1px solid #34545b;border-radius:99px;font-size:.72rem;color:#c1dddb}.hero{padding:1.25rem 0 1.5rem}.footer{border-top:1px solid #29404a;padding-top:1.2rem;margin-top:3rem;color:#a6bdc0;font-size:.8rem}
[data-testid="stFileUploader"]{background:#10252c;border:1px dashed #4e8583;border-radius:14px;padding:.7rem} [data-testid="stFileUploader"] *{color:#e0f1ef!important} [data-testid="stExpander"]{border:1px solid #31515a;background:#10232b;border-radius:12px} [data-testid="stMetric"]{background:#10242b;border:1px solid #294651;border-radius:14px;padding:1rem} [data-testid="stMetricLabel"] p{color:#c3dcda!important} [data-testid="stMetricValue"]{color:#a4edda!important} [data-testid="stAlert"]{background:#173039!important;border:1px solid #5a7778!important;color:#effbf8!important} [data-testid="stAlert"] p,[data-testid="stAlert"] span{color:#effbf8!important}.stButton button{background:#b0ecd9;color:#09221f;border:0;border-radius:10px;font-weight:700} .stButton button:hover{background:#d3faed;color:#09221f} [data-testid="stSidebar"]{background:#0c1d24} [data-testid="stCaptionContainer"] p{color:#aec6c8!important} [data-baseweb="select"] *{color:#eef8f5}div[data-baseweb="tab-list"]{gap:1rem;border-bottom:1px solid #2d4d55}button[data-baseweb="tab"]{color:#bad1d1}button[aria-selected="true"]{color:#9df0d6!important}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;transition-duration:.01ms!important}}
</style>''',unsafe_allow_html=True)

st.markdown('<div class="topbar"><div class="brand">◉ neuro<b>sage</b></div><div class="topbadge">Open research · EEG workspace</div></div>',unsafe_allow_html=True)

with st.container():
    left,right=st.columns([1.15,1],gap='large')
    with left:
        st.markdown('<div class="hero"><div class="kicker">A closer look at the signal</div><h1>Explore the patterns.<br>Understand the limits.</h1><p class="muted">A single-channel workspace for exploring MindWave recordings, temporal patterns, and the research questions behind EEG complexity.</p><div class="steps"><span class="pill">01 &nbsp; Record</span><span class="pill">02 &nbsp; Review signal</span><span class="pill">03 &nbsp; Explore patterns</span></div></div>',unsafe_allow_html=True)
    with right:
        components.html(Path(__file__).with_name('brain_view.html').read_text(encoding='utf-8'),height=390,scrolling=False)

st.markdown('<div class="notice"><strong>Research and education only.</strong> This tool cannot diagnose Alzheimer’s, estimate personal disease risk, read thoughts, or reconstruct unmeasured electrodes. The illustration is conceptual.</div>',unsafe_allow_html=True)

tab1,tab2,tab3=st.tabs(['SIGNAL EXPLORER','THE RESEARCH','HOW IT WORKS'])
with tab1:
    st.markdown('<div class="kicker">Your MindWave recording</div>',unsafe_allow_html=True)
    st.header('From signal to insight')
    st.write('Choose a recording from your device. The app examines the measured signal; no clinical model is applied.')
    with st.expander('How to prepare a recording', expanded=False):
        st.write('Use the MindWave recorder to save a file with a numeric `raw_eeg` column. Keep the sensor and ear clip in contact, sit comfortably, and note whether your eyes were open or closed. A consistent protocol matters when comparing recordings.')
    upload=st.file_uploader('Choose a MindWave recording',type=['csv'],help='CSV with a raw_eeg column. It is analyzed for the current session; do not upload another person’s data without permission.')
    if upload is None:
        a,b,c=st.columns(3)
        for col,title,body in [(a,'01 · Signal','See the recorded values and look for flat sections or large spikes.'),(b,'02 · Spectrum','Explore how power is distributed across frequency bands.'),(c,'03 · Complexity','Review how ordinal patterns vary across short windows.')]:
            col.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>',unsafe_allow_html=True)
        st.caption('Waiting for a recording. No demonstration data is presented as a real result.')
    else:
        try:
            df=pd.read_csv(upload)
            fs=int(st.number_input('Nominal sampling rate (Hz)',min_value=100,max_value=2000,value=512,step=1,help='Use the recording rate. The MindWave recorder used 512 Hz.'))
            data=validate_recording(df,fs)
        except (ValueError,UnicodeDecodeError,pd.errors.EmptyDataError,pd.errors.ParserError) as error:
            st.error(f'Unable to read this recording: {error}')
            st.stop()
        if 'condition' in df.columns and df.condition.nunique(dropna=True)>1:
            st.warning('This file contains multiple conditions. The analysis combines them; it is not a condition comparison.')
        st.subheader('Review the recording')
        st.caption('Optional: exclude startup data from the analysis. Both the original and analyzed durations remain visible.')
        max_trim=max(0.0,min(30.0,len(data)/fs-2.0))
        trim=float(st.slider('Exclude seconds from the beginning',0.0,float(max_trim),0.0,0.5)) if max_trim>=0.5 else 0.0
        start=int(trim*fs); x=data[start:]; cols=st.columns(3)
        cols[0].metric('Original samples',f'{len(data):,}')
        cols[1].metric('Analyzed duration',f'{len(x)/fs:.1f} s')
        cols[2].metric('Sampling rate',f'{fs} Hz')
        st.caption('Duration assumes equally spaced samples. The recording does not verify missing samples or signal quality.')
        st.markdown('### The recorded signal')
        stride=max(1,math.ceil(len(x)/6000)); idx=(np.arange(0,len(x),stride)+start)/fs
        st.line_chart(pd.DataFrame({'Signal (device counts)':x[::stride]},index=pd.Index(idx,name='Nominal time (seconds)')),height=220)
        st.markdown('<div class="card"><h4>How to read this</h4><p>The line moves as the recorded voltage changes. Eye blinks, muscle tension, poor contact and electrical noise can also change it. A spike is not automatically a brain event.</p></div>',unsafe_allow_html=True)
        st.caption('The display is reduced to at most 6,000 points; calculations below use all analyzed samples. A reduced plot can miss brief spikes. Values are device counts, not calibrated microvolts.')
        frequencies,psd,bands=spectral_power(x,fs)
        st.markdown('### Frequency landscape')
        st.caption('Welch estimate across the selected recording. Band totals in device counts²; bands have different widths and can include artifacts.')
        show=frequencies<=40
        st.line_chart(pd.DataFrame({'Spectral density':psd[show]},index=pd.Index(frequencies[show],name='Frequency (Hz)')),height=220)
        st.dataframe(pd.DataFrame({'Band':list(bands),'Power (counts²)':list(bands.values())}),hide_index=True,width='stretch')
        st.markdown('<div class="card"><h4>What this graph shows</h4><p>Peaks show frequencies that contribute more power to this recording. Higher power in a band is not a diagnosis or a direct measure of a mental state. Eye and muscle activity can change the spectrum.</p></div>',unsafe_allow_html=True)
        st.markdown('### Temporal pattern diversity')
        st.write('Permutation entropy summarizes how evenly short ordering patterns occur within each five-second window.')
        windows=permutation_windows(x,fs)
        if windows.empty:
            st.warning('A complete five-second window is needed for permutation entropy.')
        else:
            windows['Start (s)']=windows['Start (s)']+trim
            valid=windows['PE'].dropna()
            if len(valid):
                a,b=st.columns(2); a.metric('Mean normalized PE',f'{valid.mean():.4f}');b.metric('Complete windows',f'{len(windows)}')
                st.line_chart(windows.set_index('Start (s)')[['PE']],height=180)
            if (windows['Tied motifs (%)']>10).any():st.warning('Some windows have more than 10% tied patterns. This is an informational flag, not a clinical cutoff; excluded ties can affect comparison.')
            if windows.PE.isna().any():st.warning('At least one window has no valid untied patterns and has no PE result.')
            st.dataframe(windows,hide_index=True,width='stretch')
            st.markdown('<div class="card"><h4>What the number means</h4><p>Nearer to 1 means the observed orderings are more evenly distributed under these settings. It does not tell you whether a brain is healthy, what a person is thinking, or whether a person has Alzheimer’s.</p></div>',unsafe_allow_html=True)
            with st.expander('Which patterns appeared?'):
                st.write('These are observed ordering patterns in the first 200,000 analyzed samples—not predictions of a thought or the next EEG value. Ties are excluded.')
                sample=x[:200000]; n=len(sample)-2
                motifs=np.column_stack((sample[:n],sample[1:n+1],sample[2:n+2]))
                ties=np.any(np.diff(np.sort(motifs,axis=1),axis=1)==0,axis=1)
                valid_motifs=motifs[~ties]
                if len(valid_motifs):
                    unique, counts=np.unique(np.argsort(valid_motifs,axis=1),axis=0,return_counts=True)
                    labels=[' → '.join(str(i+1) for i in row) for row in unique]
                    st.bar_chart(pd.DataFrame({'Observed proportion':counts/counts.sum()},index=pd.Index(labels,name='Sample indices in increasing-value order')))
                    st.caption('Example: 1 → 2 → 3 means the first sample was lowest and the third highest. Frequencies describe observed patterns, not calibrated forecasts.')
                else:
                    st.warning('No untied patterns are available in this portion.')
            with st.expander('For researchers · method and limitations'):
                st.write('Non-overlapping 5-second windows; embedding dimension m=3, delay τ=1 sample; normalized by log(3!). Motifs with ties are excluded. The selected sample rate sets the physical delay. Incomplete final windows are omitted. No automatic artifact rejection or missing-sample detection is performed. Welch uses up to four seconds per segment.')
        st.download_button('Download PE table',windows.to_csv(index=False),'neurosage_pe_windows.csv','text/csv')

with tab2:
    st.markdown('<div class="kicker">The question behind the project</div>',unsafe_allow_html=True)
    st.header('Does complexity add information?')
    st.markdown('NeuroSage explores whether permutation entropy provides information beyond spectral power in EEG recordings. The current evidence is preliminary, and the MindWave page does not run an Alzheimer’s classifier.')
    st.markdown('### A first participant-level experiment')
    st.write('Your initial ds004504 experiment used the Fp1 channel, the first 60 seconds of each recording, and five-fold participant-level testing. It compared 36 Alzheimer’s and 29 healthy-control participants. These are clinical multichannel recordings, not MindWave recordings.')
    a,b,c=st.columns(3)
    for col,num,label in [(a,'57.8%','Spectral · balanced accuracy'),(b,'59.5%','Spectral + PE · balanced accuracy'),(c,'65','Participants in initial test')]:
        col.markdown(f'<div class="metric-card"><div class="metric-number">{num}</div><div class="metric-label">{label}</div><div class="metric-sub">Preliminary · one cohort</div></div>',unsafe_allow_html=True)
    st.caption('Results supplied from the earlier run. Differences of this size may be due to sampling variability; there was no independent external validation or comprehensive artifact rejection. FTD participants were not included in this binary comparison.')
    summary=json.loads(Path(__file__).with_name('pilot_summary.json').read_text(encoding='utf-8'))
    groups=summary['groups']
    st.markdown('### How did PE vary across the pilot?')
    st.write('Each person is represented by the median PE across twelve five-second windows from their first minute. These are group descriptions, not individual risk scores.')
    ranges=[]
    for name,g in groups.items():
        ranges.append({'Group':name,'Participants':g['n'],'Median PE':round(g['median'],4),'Minimum':round(g['min'],4),'Maximum':round(g['max'],4)})
    st.dataframe(pd.DataFrame(ranges),hide_index=True,width='stretch')
    edges=summary['edges']
    index=[f'{edges[i]:.2f}–{edges[i+1]:.2f}' for i in range(len(edges)-1)]
    distribution=pd.DataFrame({name:np.array(g['hist'])/g['n']*100 for name,g in groups.items()},index=pd.Index(index,name='PE interval'))
    st.bar_chart(distribution,height=260)
    st.caption('Bars show the percentage of each group in each PE interval. The distributions overlap; differences cannot be used to classify a person. Values use 500 Hz clinical data, m=3 and τ=1 sample, and cannot be directly compared with a 512 Hz MindWave recording.')
    with st.expander('Pilot details and error counts'):
        comparisons=[]
        for key,label in [('spectral','Spectral only'),('spectral_plus_pe','Spectral + PE')]:
            v=summary['metrics'][key]
            comparisons.append({'Model':label,'Balanced accuracy':f"{v['balanced_accuracy']*100:.1f}%",'ROC-AUC':f"{v['roc_auc']:.3f}",'AD correct':f"{int(v['tp'])}/36",'Control correct':f"{int(v['tn'])}/29"})
        st.dataframe(pd.DataFrame(comparisons),hide_index=True,width='stretch')
        st.write('The models used four log band-power features with or without PE, standardized inside each training fold. Results come from one fixed five-fold split and do not measure uncertainty or external performance. The public dataset is preprocessed; a zero tie rate in this table is not proof of artifact-free EEG.')
    st.markdown('### Checking sensitivity to the split')
    r=summary['exploratory_repeated_splits']
    st.write(f"In an additional exploratory check using {r['n']} different participant-wise five-fold splits, the spectral-only median balanced accuracy was {r['spectral_median']*100:.1f}% and spectral + PE was {r['combined_median']*100:.1f}%. Adding PE was higher in {r['improved']} splits, equal in {r['tied']}, and lower in {r['worse']}.")
    st.caption('The same 65 people appear in every split, so these are not 30 independent studies, a confidence interval, or external validation. This post-hoc stability check cannot establish clinical benefit.')
    st.markdown('### What would strengthen the evidence')
    st.markdown('1. Review signal quality and artifact sensitivity.\n2. Compare spectral-only and spectral-plus-PE models using participant-wise splits.\n3. Evaluate across repeated splits and independent datasets.\n4. Study whether results transfer to the actual MindWave device and intended population.')
    st.link_button('Read the dataset documentation','https://github.com/OpenNeuroDatasets/ds004504')

with tab3:
    st.markdown('<div class="kicker">A guide to the science</div>',unsafe_allow_html=True)
    st.header('One sensor. Many questions.')
    st.write('A MindWave forehead sensor captures one mixture of electrical activity and noise. It cannot independently measure what happens at other scalp locations.')
    st.markdown('### Explore the illustrated regions')
    region=st.selectbox('Select a region', ['Fp1 · approximate MindWave location','Frontal area','Central area','Occipital area'])
    texts={'Fp1 · approximate MindWave location':'An approximate left-forehead electrode location. It is sensitive to nearby eye and facial activity as well as brain signals. The illustration is not a real electrode map.','Frontal area':'Located toward the front of the head. A signal from this area is not a direct readout of thoughts or personality.','Central area':'Near the top of the scalp. Research on motor imagery often studies central sensors; a forehead-only recording does not measure these locations.','Occipital area':'Toward the back of the head. Eyes-open and eyes-closed alpha research often considers posterior electrodes; the MindWave does not measure them directly.'}
    st.info(texts[region]);st.caption('Regions are explanatory; selecting one does not display measured regional activity.')
    st.markdown('### Foundation models, without the hype')
    st.write('Meta’s Universal Brain Model is a research encoder that can produce learned representations from supported brain recordings. It is not integrated here. Single-channel MindWave compatibility and any downstream task would require separate validation. It does not infer an individual’s thoughts or reconstruct missing channels in this app.')
    st.caption('Meta lists its code under MIT and its released weights under CC BY-NC 4.0; check the exact license before reuse. The MIND-EEG paper lists ds004504 in its pretraining corpus, which matters when assessing independence.')
    st.markdown('[Universal Brain Model](https://github.com/facebookresearch/universal-brain) · [MIND-EEG paper](https://arxiv.org/abs/2612.24072) · [Dataset description](https://github.com/OpenNeuroDatasets/ds004504)')

st.markdown('<div class="footer">NEUROSAGE &nbsp; / &nbsp; EEG RESEARCH WORKSPACE<br>Designed to make methods understandable and uncertainty visible.</div>',unsafe_allow_html=True)
