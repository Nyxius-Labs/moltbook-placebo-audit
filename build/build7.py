import sys
import json, re, math, numpy as np
R='results/'
J=lambda f:json.load(open(R+f))
LI=J('li_mechanism_v3.json'); LE=J('li_mechanism_v3_end0208.json'); ST=J('li_straddle.json'); PLA=J('placebo_v3b.json'); PL=PLA['posts_only']; PLc=PLA['posts_comments']
G=J('grid_v2.json'); EX=J('extra_v3.json'); WI=J('window_integrity_v2.json'); TW=J('li_textwindow.json'); NE=J('numbers_extra.json'); DC=J('decomp.json'); D44=J('decomp44.json'); MV=J('matched_vs_unmatched.json'); TRN=J('trunc.json'); CUT=J('cutoff.json'); AM=J('agematch.json'); SENS=J('sens.json'); EST=J('established.json'); COH=J('cohort.json'); DS=J('day_share_v2.json')
pc1=lambda x:f'{100*x:.1f}'; pct=lambda x:f'{100*x:.0f}\\%'; f2=lambda x:f'{x:.2f}'; f3=lambda x:f'{x:.3f}'
fm=lambda s:s.replace('-','$-$')
rep={}
A=lambda k:np.array([x[k] for x in DC]); med=lambda x:float(np.nanmedian(x))
pub=LI['published_0201_1735|delete=1']; rep['ABS_PUB_GAP']=pc1(pub['diff'])
rep['D_N']=str(len(DC)); rep['D_ALL']=fm(pc1(med(A('gap_all')))); rep['D_H_FULL']=fm(pc1(med(A('gap_H_fullcov')))); rep['D_H_PRE']=fm(pc1(med(A('gap_H_precov')))); rep['D_L']=fm(pc1(med(A('gap_L'))))
rep['D_ALL_SHARE']=pct((A('gap_all')>0.10).mean()); rep['D_LAST']=pc1(A('gap_all')[-1])
rep['D_RET_H']=pct(1-med(A('share_ret_in_L'))); rep['D_ALL_H']=pct(1-med(A('share_all_in_L'))); rep['D_IRR_H']=pct(med(A('irr_H'))); rep['D_IRR_L']=pct(med(A('irr_L'))); rep['D_COMP']=pct(med(A('composition')/A('gap_all')))
five=D44['five']; rep['D44_PUB_H']=pc1(five['published']['gap_H_fullcov']); rep['D44_H_RANGE']=f"{pc1(min(v['gap_H_fullcov'] for v in five.values()))} to {pc1(max(v['gap_H_fullcov'] for v in five.values()))}"
h12=[five['placebo_+1']['gap_H_fullcov'],five['placebo_+2']['gap_H_fullcov']]; rep['D44_PLC_H']=f"{pc1(min(h12))} and {pc1(max(h12))}"
sk=('published','placebo_-1','placebo_+1','placebo_+2','placebo_+3'); rg=lambda f:f"{min(f(k) for k in sk):.1f} to {max(f(k) for k in sk):.1f}\\%"
rep['STR_RET']=rg(lambda k:100*ST[k]['share_straddle_returners']); rep['STR_NON']=rg(lambda k:100*ST[k]['share_straddle_nonreturners']); rep['STR_IRR']=rg(lambda k:100*ST[k]['irr_share_straddlers'])
rep['MV_SHUF']=pc1(MV['published']['shuffle_gap_vs_all_mean']); rep['MV_UN']=pc1(MV['published']['gap_unmatched']); rep['MV_MATCHED']=pc1(MV['published']['gap_matched'])
rs=D44['rolling44_summary']; rep['R44_PUB']=f2(five['published']['auc_H_precov']); rep['R44_MED']=f2(rs['auc_median']); rep['R44_MIN']=f2(rs['auc_min']); rep['R44_MAX']=f2(rs['auc_max']); rep['R44_N']=str(rs['n'])
rep['LI_TEXT_GAP']=pc1(TW['li_text_window_deleted']['gap'])
ge=[LE[k]['diff'] for k in LE if k.endswith('delete=1')]; rep['END_RANGE']=f"{100*min(ge):.0f} to {100*max(ge):.0f}"
rep['ABS_PUB_AUC']=f2(PL['published']['auc_cov']); rep['ABS_REAL_AUC']=f2(PL['real_gap']['auc_cov'])
pls=PL['placebos_nonoverlap']; rec=[PL['published']['auc_recency'],PL['real_gap']['auc_recency']]+[x['auc_recency'] for x in pls]; rep['ABS_REC_RANGE']=f'{min(rec):.2f} to {max(rec):.2f}'
rep['POSTS_HR']=f"{EX['posts_per_hour_24h_before_gap']:,.0f}"; rep['CTR_UP']=str(EX['n_bins_with_increase']); rep['CTR_BINS']=str(EX['n_bins']); rep['CTR_SLOW']=str(int([d for b,d in EX['counter_3h_bins_within_window'] if b.startswith('2026-02-03 03')][0]))
pw=WI['published_window']; cs=[WI[k] for k in WI if k.startswith('control')]
rep['INT_WS']=f"{100*pw['whole_second_share']:.2f}\\%"; rep['INT_WS_C']=f"{100*min(c['whole_second_share'] for c in cs):.2f}\\% to {100*max(c['whole_second_share'] for c in cs):.2f}\\%"
rep['INT_DEBUT']=pct(pw['debut_share']); rep['INT_DEBUT_C']=f"{100*min(c['debut_share'] for c in cs):.0f}\\% to {100*max(c['debut_share'] for c in cs):.0f}\\%"
rep['N_CLASSIFIED']=f"{LI['published_0201_1735|delete=0']['n']:,}"
ia=[LI[k]['irr_all'] for k in LI if k.endswith('delete=1')]; rep['IRR_ALL_RANGE']=f"{100*min(ia):.0f}\\% to {100*max(ia):.0f}\\%"
rep['PL_N']=str(PL['summary']['n']); rep['PL_TREND']=fm(f"correlation {PL['summary']['trend_corr_with_time']:.2f} with start time")
nr=PL['summary']['nearest_to_real']; npb=PL['summary']['nearest_to_published']
rep['NEAR_REAL']=' and '.join(f3(x['auc']) for x in nr); rep['NEAR_PUB']=' and '.join(f3(x['auc']) for x in npb)
rep['NEAR_REAL_D']=f"{min(x['auc'] for x in nr)-PL['real_gap']['auc_cov']:.3f} to {max(x['auc'] for x in nr)-PL['real_gap']['auc_cov']:.3f}"; rep['NEAR_PUB_D']=f"{min(x['auc'] for x in npb)-PL['published']['auc_cov']:.3f} to {max(x['auc'] for x in npb)-PL['published']['auc_cov']:.3f}"
rep['B_RANGE']=fm(f"{PL['real_gap']['b_cov']:.2f} at the real gap, {PL['published']['b_cov']:.2f} at the published window and {PL['summary']['b_cov_min']:.2f} to {PL['summary']['b_cov_max']:.2f} across placebos")
rep['COMMENT_AUC_MAX']=f3(max(abs(a['auc_cov']-c['auc_cov']) for a,c in zip([PL['published'],PL['real_gap']]+PL['placebos_nonoverlap'],[PLc['published'],PLc['real_gap']]+PLc['placebos_nonoverlap']))); rep['COMMENT_AUC_D']=f3(max(abs(PL['published']['auc_cov']-PLc['published']['auc_cov']),abs(PL['real_gap']['auc_cov']-PLc['real_gap']['auc_cov'])))
rep['PLR']=f"{min(x['auc_cov'] for x in pls):.2f} to {max(x['auc_cov'] for x in pls):.2f}"
# grid
rep['GRID_CELLS']='9'
ex=[max(G[f'posts|ret{h_}h|min{m}']['real']['auc_cov'],G[f'posts|ret{h_}h|min{m}']['pub']['auc_cov'])-G[f'posts|ret{h_}h|min{m}']['placebo_auc_max'] for h_ in (1,6,24) for m in (5,10,20)]; rep['GRID_EXCEED']=f"{max(ex):.3f}"
rep['GRID_N20_REAL']=f"{G['posts|ret6h|min20']['real']['n']:,}"; rep['GRID_N20_PUB']=f"{G['posts|ret6h|min20']['pub']['n']:,}"; rep['GRID_MAX20']=f2(max(G[f'posts|ret{h_}h|min20']['placebo_auc_max'] for h_ in (1,6,24)))

import math
rep['ABS_PUB_KEPT']=pc1(LI['published_0201_1735|delete=0']['diff'])
roll=TRN['rolling']; HZ=['H6','H12','H24','H60','H120','HNone']
mm=lambda h,k:float(np.nanmedian([r[h][k] for r in roll]))
rep['T_H6']=pc1(mm('H6','gap_all')).replace('-','$-$'); rep['T_H120']=pc1(mm('H120','gap_all')); rep['T_HFULL']=pc1(mm('HNone','gap_all')); rep['TR_N']=str(len(roll))
days={}
for x in DC: days.setdefault(x['start'][:10],[]).append(x['gap_all'])
dk=sorted(d for d in days if d<='2026-02-08'); rep['DAYS']=', '.join(f"{100*np.median(days[d]):.0f}" for d in dk)
cm=lambda k:pc1(np.median([x['gap_H_full'] for x in CUT[str(k)]])).replace('-','$-$')
rep['CUT3']=cm(3); rep['CUT5']=cm(5); rep['CUT10']=cm(10)
rep['GRID_NPL']=str(G['posts|ret6h|min5']['n_placebos'])
rr=[G[f'posts|ret{h_}h|min{m}']['real']['auc_cov'] for h_ in (1,6,24) for m in (5,10,20)]; pp=[G[f'posts|ret{h_}h|min{m}']['pub']['auc_cov'] for h_ in (1,6,24) for m in (5,10,20)]
rep['GRID_REAL_RNG']=f"{min(rr):.2f} to {max(rr):.2f}"; rep['GRID_PUB_RNG']=f"{min(pp):.2f} to {max(pp):.2f}"
rep['GRID_EXCEED']=f"{math.ceil(max(ex_)*1000)/1000:.3f}" if False else rep.get('GRID_EXCEED')


WM=AM['windows']; Am=lambda k:np.array([x[k] for x in WM],float)
rep['M_N']=pc1(np.nanmedian(Am('matched_n'))); rep['M_AGE']=fm(pc1(np.nanmedian(Am('matched_age')))); rep['M_AGE_N10']=str(int((Am('matched_age')>0.10).sum()))
irr_b=[[x['irr_by_age'][b_] for x in WM if x['irr_by_age'][b_] is not None] for b_ in range(6)]; rs_b=[[x['ret_share_by_age'][b_] for x in WM if x['ret_share_by_age'][b_] is not None] for b_ in range(6)]; sh0=[x['all_share_by_age'][0] for x in WM]
rep['AGE_UNBORN']=pct(np.median(sh0)); rep['AGE_IRR_UNBORN']=pct(np.median(irr_b[0])); meds=[np.median(irr_b[b_]) for b_ in range(1,6)]; rep['AGE_IRR_OLD']=f"{100*min(meds):.0f}\\% to {100*max(meds):.0f}\\%"
rep['AGE_RET_UNBORN']=f"{100*np.median(rs_b[0]):.1f}\\%"; rm=[np.median(rs_b[b_]) for b_ in range(1,6)]; rep['AGE_RET_OLD']=f"{100*min(rm):.0f}\\% to {100*max(rm):.0f}\\%"
FP=AM['fixedpop']; fk=lambda H,nm:np.median([x[f'{nm}_H{H}'] for x in FP if x.get(f'{nm}_H{H}') is not None])
rep['FP_N']=f"{int(np.median([x['pop_n'] for x in FP])):,}"; fv=[fk(H,'fixed') for H in (6,12,24,60,120,None)]; rep['FP_MIN']=fm(pc1(min(fv))); rep['FP_MAX']=pc1(max(fv)); rep['VAR_6']=fm(pc1(fk(6,'varying'))); rep['VAR_FULL']=pc1(fk(None,'varying'))
sm=lambda nm,k:np.nanmedian([r[k] for r in SENS[nm]])
rep['SENS_BASE']=pc1(sm('base_end10','gap_all')); rep['SENS_END8']=pc1(sm('end8','gap_all')); rep['SENS_END7']=pc1(sm('end7','gap_all')); rep['SENS_SUB']=pc1(sm('keep_subsecond','gap_all')); rep['SENS_MIN10']=fm(pc1(sm('min10','gap_all')))
rep['SENS_N10']=f"{int(sm('base_end10','n')):,}"; rep['SENS_N7']=f"{int(sm('end7','n')):,}"
import math
def mde(n,r):
    n1=r*n; n0=n-n1; se=math.sqrt((n1+n0+1)/(12*n1*n0)); return 0.5+2.8*se
pu=PL['published']; re_=PL['real_gap']
rep['MDE_RNG']=f"{mde(re_['n'],re_['ret']):.2f} to {mde(pu['n'],pu['ret']):.2f}"; rep['LI_AUC']=f"{(0.877+(1-0.369))/2:.2f}"
rep['POW_PUB_N']=f"{pu['n']:,}"; rep['POW_PUB_R']=f"{round(pu['n']*pu['ret']):,}"; rep['POW_REAL_N']=f"{re_['n']:,}"; rep['POW_REAL_R']=f"{round(re_['n']*re_['ret']):,}"


ea=lambda k:np.array([x[k] for x in EST],float)
rep['EST_GAP']=fm(pc1(np.median(ea('gap_all_est')))); rep['EST_P']=fm(f"P10 {pc1(np.percentile(ea('gap_all_est'),10))} to P90 {pc1(np.percentile(ea('gap_all_est'),90))}")
rep['DEB_GAP']=fm(pc1(np.median(ea('gap_all_deb')))); rep['DEB_SHARE']=pct(np.median(ea('share_returners_debut'))); rep['IRR_EST']=pct(np.median(ea('irr_est')))
rep['M_AGE_FIRST']=fm(pc1(WM[0]['matched_age'])); rep['M_AGE_LAST']=fm(pc1([w for w in WM if w['start'].startswith('2026-02-08 00')][0]['matched_age'])); rep['M_AGEN']=fm(pc1(np.nanmedian(Am('matched_age_n'))))
rep['FP_NW']=str(len(FP)); fl=[x[f'fixed_H{H}'] for x in FP for H in (6,12,24,60,120,None) if x.get(f'fixed_H{H}') is not None]; rep['FP_LO']=fm(pc1(min(fl))); rep['FP_HI']=pc1(max(fl))
rep['SENS_M10']=fm(pc1(sm('base_end10','matched_age'))); rep['SENS_M8']=fm(pc1(sm('end8','matched_age'))); rep['SENS_M7']=fm(pc1(sm('end7','matched_age')))
rep['COH_SHARE']=pct(COH['share_first_on_or_after_0208']); rep['COH_IRR_LATE']=pct(COH['irr_late']); rep['COH_IRR_EARLY']=pct(COH['irr_early'])
rep['D9']=pct(DS['share_0209']); rep['N_POSTS14']=f"{DS['total']:,}"
rep['NS_GAP']=pc1(ST['published']['non_stragglers' if False else 'non_straddlers']['gap'])
rep['PL_SD']=f"{np.std([x['auc_cov'] for x in pls],ddof=1):.3f}"
rep['GRID_PUB_MAX']=f2(max(pp)); rep['GRID_PMAX']=f3(max(G[f'posts|ret{h_}h|min{m}']['placebo_auc_max'] for h_ in (1,6,24) for m in (5,10,20)))
zz=[(G[f'posts|ret{h_}h|min{m}']['pub']['auc_cov']-G[f'posts|ret{h_}h|min{m}']['placebo_auc_mean'])/G[f'posts|ret{h_}h|min{m}']['placebo_auc_sd'] for h_ in (1,6,24) for m in (5,10,20)]; rep['GRID_Z']=f"{min(zz):.1f} to {max(zz):.1f}"

DCJ=J('dropcohort.json'); dw=DCJ['windows']; assert len(dw)==33
rep['DC_GAP']=fm(pc1(np.median([x['gap_drop'] for x in dw]))); rep['DC_IRR_UNP']=pct(np.median([x['irr_unposted_early'] for x in dw if x['irr_unposted_early'] is not None]))
rep['RET_IRR']=pct(np.median([x['irr_ret'] for x in dw])); rep['ALL_IRR']=pct(np.median([x['irr_all'] for x in dw])); rep['DC9']=fm(pc1(np.median([x['gap_drop9'] for x in dw]))); rep['DC10']=fm(pc1(np.median([x['gap_drop10'] for x in dw]))); rep['DC_SPAN']=fm(pc1(np.median([x['gap_span24'] for x in dw])))
rep['EST_RET_ALL']=pc1(np.median([x['gap_histret_all'] for x in dw])); rep['DEB_NR']=pc1(np.median(ea('gap_nr_deb')))
NDJ=J('nodeletion.json'); rep['NODEL']=', '.join(fm(pc1(NDJ[k]['nodelete'])) for k in ('pub','p-1','p+1','p+2','p+3')); rep['SENS_COMB']=fm(pc1(sm('subsecond_min10','gap_all')))
PCJ=J('positive_control_v4.json'); li=[]; p_=[]; nullp=[]
for w in ('published','real_gap'):
    for k,v in PCJ[w].items():
        if isinstance(v,dict):
            li.append(v['li_877'])
            for kk in v:
                if kk!='li_877' and isinstance(v[kk],dict): p_.append(v[kk])
            nullp.append(v['null_p95'])
rep['PC_AUC']=f"{min(x['auc_mean'] for x in li):.2f} to {max(x['auc_mean'] for x in li):.2f}"; rep['PC_DET']=pct(min(x['frac_above_null_p95'] for x in li)); rep['PC_NULL']=f"{min(nullp):.2f} to {max(nullp):.2f}"
wk=[x for x in p_ if x['lift_vs_li']<=0.5]; rep['PC_WEAK']=f"{sum(x['frac_above_null_p95']>=0.9 for x in wk)} of {len(wk)} weaker-effect cells (detection at least 90\\%)"
P3=LI['placebo_+3|delete=1']; rep['P3_RET']=f"{P3['returners']:,}"; rep['P3_GAP']=fm(pc1(P3['diff']))
rep['RR_UNP']=f"{100*np.median([x['ret_unposted'] for x in dw]):.1f}\\%"; rep['RR_POS']=pct(np.median([x['ret_posted'] for x in dw]))
SPJ=J('span_trunc.json'); sb=SPJ['by_horizon']
rep['SP_N']=f"{SPJ['n_common']:,}"; rep['SP6']=pct(sb['6']['irr_common']); rep['SP24']=pct(sb['24']['irr_common']); rep['SP96']=pct(sb['96']['irr_common']); rep['SPALL']=pct(sb['None']['irr_common'])
def t_span():
    labs={'6':'6 h','12':'12 h','24':'24 h','48':'48 h','96':'96 h','168':'168 h','None':'Full sample'}
    t='\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrr}\n\\toprule\nPosts within & N & All & Fixed set \\\\\n\\midrule\n'
    for k in ('6','12','24','48','96','168','None'):
        x=sb[k]; t+=labs[k]+f" & {x['n_qualify']:,} & {pct(x['irr_qualify'])} & {pct(x['irr_common'])} \\\\\n"
    t+=f"\\bottomrule\n\\end{{tabular}}\n\\caption{{Share of irregular posters (CoV above 1; N is the number of qualifying accounts, All their irregular share) when CoV uses only posts within a given time of the account's first post, for the {SPJ['n_early']:,} accounts that first post before 31 January 12:00. The fixed set holds the {SPJ['n_common']:,} accounts that qualify at every horizon.}}\n\\label{{tab:span}}\n\\end{{table}}"
    return t
rep['T_SPAN']=t_span()
CIJ=J('ci_bootstrap.json'); ci=CIJ['ci']; ciR=lambda k:fm(f"{100*ci[k][0]:.1f} to {100*ci[k][1]:.1f}")
rep['CI_ALL']=ciR('all'); rep['CI_EST']=ciR('already_posted'); rep['CI_DC']=ciR('drop_cohort'); rep['CI_SPAN']=ciR('span24')
rep['SHUF_RNG']=fm(f"{100*CIJ['shuffle']['p2_5']:.1f} to {100*CIJ['shuffle']['p97_5']:.1f}")
dp=CIJ['deletion_paired']; rep['DEL_EFF']=f"{100*min(v['diff'] for v in dp.values()):.0f} to {100*max(v['diff'] for v in dp.values()):.0f}"; rep['DEL_CI']=f"{100*min(v['ci'][0] for v in dp.values()):.0f} to {100*max(v['ci'][1] for v in dp.values()):.0f}"
rep['DEL_PUB']=f"{pc1(dp['published']['diff'])} ({pc1(dp['published']['ci'][0])} to {pc1(dp['published']['ci'][1])})"
def t_pc():
    t='\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lrrr}\n\\toprule\nEffect & Cells & Mean AUC & Above simulated null P95 \\\\\n\\midrule\n'
    allc=[]
    for w in ('published','real_gap'):
        for k,v in PCJ[w].items():
            if isinstance(v,dict): allc+=[vv for vv in v.values() if isinstance(vv,dict) and 'lift_vs_li' in vv]
    for lab,lo,hi in (('100\\%',0.99,1.01),('40 to 48\\%',0.39,0.5),('29 to 30\\%',0.28,0.31),('18 to 19\\%',0.17,0.2)):
        cs=[c for c in allc if lo<=c['lift_vs_li']<=hi]
        a=[c['auc_mean'] for c in cs]; d1=[c['frac_above_null_p95'] for c in cs]; d2=[c['frac_above_placebo_max'] for c in cs]
        t+=lab+f" & {len(cs)} & {min(a):.2f} to {max(a):.2f} & {pct(min(d1))} to {pct(max(d1))} \\\\\n"
    t+="\\bottomrule\n\\end{tabular}\n\\caption{Detection in the latent-cadence simulation (real account counts and return rates, synthetic cadence) for the published window and the observed dip, over three base irregular shares and two separabilities. Effect is the share of the original's implied size. Entries are ranges over cells with 200 draws each, and the last column is the share of draws above the 95th percentile of the simulation's own null (no cadence effect), which is higher than the real placebo AUCs because the simulated gaps are independent. }\n\\label{tab:pc}\n\\end{table}"
    return t
rep['T_PC']=t_pc()
RIJ=J('real_inject.json'); XT=RIJ['crosstab']
ri=lambda w,p,k:RIJ[w]['by_p'][p][k]
rep['RI_P02_IRR']=pct(ri('published','0.2','irr_share_returners')); rep['RI_P02_AUC']=f3(ri('published','0.2','auc_mean')); rep['RI_P08_IRR']=pct(ri('published','0.8','irr_share_returners')); rep['RI_P08_AUC']=f3(ri('published','0.8','auc_mean')); rep['RI_BASE_IRR']=pct(ri('published','0.0','irr_share_returners'))
rep['RI_DIP_P02']=pct(ri('real_gap','0.2','frac_above_placebo_max')); rep['RI_DIP_P04_IRR']=pct(ri('real_gap','0.4','irr_share_returners'))
rep['XT_L24']=f"{100*XT['all_ge24']['late']['irr']:.1f}\\%"; rep['XT_E24']=f"{100*XT['all_ge24']['early']['irr']:.1f}\\%"; rep['XT_L_S']=pct(XT['<24']['late']['irr']); rep['XT_E_S']=pct(XT['<24']['early']['irr']); rep['XT_NL_S']=f"{XT['<24']['late']['n']:,}"
CIC=CIJ['ci_cluster_day']; cic=lambda k:fm(f"{100*CIC[k][0]:.1f} to {100*CIC[k][1]:.1f}")
rep['CIC_ALL']=cic('all'); rep['CIC_EST']=cic('already_posted'); rep['CIC_SPAN']=cic('span24'); rep['CIC_DC']=cic('drop_cohort')
EL=CIJ['early_late']; el=lambda k,w:fm(pc1(EL[k][w]))
rep['EL_EST_F']=el('already_posted','first10'); rep['EL_EST_L']=el('already_posted','last10'); rep['EL_DC_F']=el('drop_cohort','first10'); rep['EL_DC_L']=el('drop_cohort','last10'); rep['EL_SP_F']=el('span24','first10'); rep['EL_SP_L']=el('span24','last10')
TH=CIJ['span_threshold']; thf=lambda k:fm(pc1(TH[k]['median']))
for k_ in ('12','18','24','30','96'): rep['TH'+k_]=thf(k_)
rep['DEL_HEAD']=f"{float(pc1(LI['published_0201_1735|delete=1']['diff']))-float(pc1(LI['published_0201_1735|delete=0']['diff'])):.1f}"
FNJ=RIJ['fine_under24']; rep['FN_L']=pct(FNJ['12-24|5-9']['late']['irr']); rep['FN_E']=pct(FNJ['12-24|5-9']['early']['irr']); rep['N_GE24']=f"{XT['all_ge24']['early']['n']+XT['all_ge24']['late']['n']:,}"
rep['UNEXP']=f"{50.8-100*LI['published_0201_1735|delete=1']['diff']:.0f}"
def t_ri():
    t='\\begin{table}[t]\n\\centering\n\\footnotesize\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nPause & Removed & Irr. ret. & AUC & Above max. \\\\\n\\midrule\n'
    for w,lab in (('published','Published'),('real_gap','Dip')):
        for p_ in ('0.0','0.2','0.4','0.6','0.8'):
            v=RIJ[w]['by_p'][p_]; t+=f"{lab if p_=='0.0' else ''} & {pct(float(p_))} & {pct(v['irr_share_returners'])} & {f3(v['auc_mean'])} & {pct(v['frac_above_placebo_max'])} \\\\\n"
        t+='\\midrule\n' if w=='published' else ''
    t+="\\bottomrule\n\\end{tabular}\n\\caption{Real-data positive control. The real pre-pause accounts and their real six-hour returns are kept, and returns of accounts with CoV at most 1 are removed with the probability shown in the second column, which makes returners more irregular (Irr. ret. is the irregular share among returners). Entries are means over 200 draws; the last column is the share of draws with AUC above the largest of the 26 real placebo AUCs (0.524).}\n\\label{tab:ri}\n\\end{table}"
    return t
rep['T_RI']=t_ri()
def t_xt():
    t='\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nObserved span & N early & Irr. early & N late & Irr. late \\\\\n\\midrule\n'
    for k,lab in (('<24','Under 24 h'),('24-48','24 to 48 h'),('48-96','48 to 96 h'),('96+','96 h or more')):
        e=XT[k].get('early'); l=XT[k].get('late')
        t+=lab+f" & {e['n']:,} & {pct(e['irr'])} & "+(f"{l['n']:,} & {pct(l['irr'])}" if l else "0 & --")+" \\\\\n"
    t+="\\bottomrule\n\\end{tabular}\n\\caption{Irregular share (CoV above 1, original construction) among the 30,205 classified authors by observed span, from first to last post in the sample, and by whether the first post is before (early) or on or after (late) 8 February. Irr. is the irregular share.}\n\\label{tab:xt}\n\\end{table}"
    return t
rep['T_XT']=t_xt()
# T_PC: drop placebo max column
def t_fn():
    t='\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llrrrr}\n\\toprule\nSpan & Posts & N early & Irr. early & N late & Irr. late \\\\\n\\midrule\n'
    for k in ('<6|5-9','<6|10+','6-12|5-9','6-12|10+','12-24|5-9','12-24|10+'):
        sp,pc_=k.split('|'); v=FNJ[k]; e=v['early']; l=v['late']
        t+=f"{sp} h & {pc_} & {e['n']:,} & {pct(e['irr'])} & {l['n']:,} & {pct(l['irr'])} \\\\\n"
    t+="\\bottomrule\n\\end{tabular}\n\\caption{Irregular share (Irr.) among classified authors observed for under 24 hours, by span band, number of posts and whether the first post is before (early) or on or after (late) 8 February.}\n\\label{tab:fn}\n\\end{table}"
    return t
rep['T_FN']=t_fn()

def fig_roll():
    ES={x['start']:x for x in EST}; pts={k:[] for k in ('all','est','dc','sp')}
    for i,x in enumerate(DCJ['windows']):
        s=x['start']; 
        if s not in ES: continue
        pts['all'].append((i,100*x['gap_all'])); pts['dc'].append((i,100*x['gap_drop'])); pts['sp'].append((i,100*x['gap_span24'])); pts['est'].append((i,100*ES[s]['gap_all_est']))
    starts=[x['start'] for x in DCJ['windows']]
    co=lambda k:' '.join(f'({i},{v:.2f})' for i,v in pts[k])
    xt=','.join(str(i) for i in range(0,len(starts),4)); xl=','.join('{'+starts[i][5:10].replace('-','/')+'}' for i in range(0,len(starts),4))
    f=("\\begin{figure}[t]\n\\centering\n\\begin{tikzpicture}\n\\begin{axis}[width=\\columnwidth,height=0.62\\columnwidth,xlabel={Window start (month/day, 2026)},ylabel={Gap (points)},xmin=0,xmax="+str(len(starts)-1)+",xtick={"+xt+"},xticklabels={"+xl+"},ymin=-18,ymax=36,grid=major,grid style={gray!20},tick label style={font=\\footnotesize},label style={font=\\footnotesize},legend style={font=\\footnotesize,at={(0.98,0.98)},anchor=north east,draw=none,fill=white,fill opacity=0.8},legend cell align=left]\n"
       "\\addplot[thick,color=black] coordinates {"+co('all')+"};\\addlegendentry{Original}\n"
       "\\addplot[thick,color={rgb,255:red,0;green,114;blue,178}] coordinates {"+co('est')+"};\\addlegendentry{Already posted}\n"
       "\\addplot[thick,dashed,color={rgb,255:red,213;green,94;blue,0}] coordinates {"+co('dc')+"};\\addlegendentry{Cohort dropped}\n"
       "\\addplot[thick,dotted,color={rgb,255:red,0;green,158;blue,115}] coordinates {"+co('sp')+"};\\addlegendentry{Span $\\geq$ 24 h}\n"
       "\\addplot[thin,gray] coordinates {(0,0) ("+str(len(starts)-1)+",0)};\n\\end{axis}\n\\end{tikzpicture}\n"
       "\\caption{Median gap (irregular share among returners minus the share in the comparison group) by start of the six-hour window, for the original construction and three controls. The original gap declines as the sample's end approaches. The already-posted and cohort-dropped gaps are near zero in the middle of the sample, positive early and negative late, and the span-filtered gap overshoots below zero.}\n\\label{fig:roll}\n\\end{figure}")
    return f
rep['F_ROLL']=fig_roll()
def fig_span():
    hs=['6','12','24','48','96','168','None']; xs=[6,12,24,48,96,168,336]
    c1=' '.join(f'({x},{100*sb[h]["irr_common"]:.1f})' for h,x in zip(hs,xs)); c2=' '.join(f'({x},{100*sb[h]["irr_qualify"]:.1f})' for h,x in zip(hs,xs))
    f=("\\begin{figure}[t]\n\\centering\n\\begin{tikzpicture}\n\\begin{axis}[width=\\columnwidth,height=0.62\\columnwidth,xmode=log,log basis x=2,xlabel={Hours of each account's series used (336 = full sample)},ylabel={Irregular share (\\%)},xmin=5,xmax=400,ymin=0,ymax=80,xtick={6,12,24,48,96,168,336},xticklabels={6,12,24,48,96,168,336},grid=major,grid style={gray!20},tick label style={font=\\footnotesize},label style={font=\\footnotesize},legend style={font=\\footnotesize,at={(0.98,0.05)},anchor=south east,draw=none,fill=white,fill opacity=0.8},legend cell align=left]\n"
       "\\addplot[thick,mark=*,mark size=1.5pt,color={rgb,255:red,0;green,114;blue,178}] coordinates {"+c1+"};\\addlegendentry{Same "+f"{SPJ['n_common']:,}"+" accounts}\n"
       "\\addplot[thick,dashed,mark=square*,mark size=1.5pt,color={rgb,255:red,213;green,94;blue,0}] coordinates {"+c2+"};\\addlegendentry{All qualifying accounts}\n"
       "\\end{axis}\n\\end{tikzpicture}\n\\caption{Irregular share (CoV above 1) when each early account's CoV uses only the posts within the given time of its first post, for the accounts that first post before 31 January 12:00. The same accounts become more irregular as their observed span grows.}\n\\label{fig:span}\n\\end{figure}")
    return f
rep['F_SPAN']=fig_span()
# tables
ea=lambda k:np.array([x[k] for x in EST],float)
ARX_ROLL=('arxiv' in sys.argv[1]) if len(sys.argv)>1 else False
def t_roll():
    rows=[('Returners minus all (original)',Am('gap_all')),('Returners minus non-returners',Am('unmatched')),('Matched on total posts',Am('matched_n')),('Matched on first-post hour',Am('matched_age')),('Already posted at window start',ea('gap_all_est')),('Dropping 8 to 10 February cohort',np.array([x['gap_drop'] for x in DCJ['windows']])),('Debutants in window',ea('gap_all_deb')),('Accounts with history, original CoV',A('gap_H_fullcov')),('Accounts with history, earlier-posts CoV',A('gap_H_precov'))]
    if ARX_ROLL: rows=[r for r in rows if r[0] in ('Returners minus all (original)','Already posted at window start','Dropping 8 to 10 February cohort','Accounts with history, original CoV','Accounts with history, earlier-posts CoV')]
    t='\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nGap in points & N & Median & P10 to P90 & $>$10 \\\\\n\\midrule\n'
    for lab,a_ in rows:
        a_=a_[~np.isnan(a_)]
        t+=lab+' & '+f"{len(a_)} & "+fm(f"{pc1(np.median(a_))} & {pc1(np.percentile(a_,10))} to {pc1(np.percentile(a_,90))}")+f" & {int((a_>0.10).sum())} \\\\\n"
    t+='\\bottomrule\n\\end{tabular}\n\\caption{Gap between the share of irregular posters (CoV above 1, over all posts in 28 January to 10 February) among authors who post in a six-hour window and the share in the comparison group, over windows that start every six hours from 31 January to 8 February with no pause and no deletion. Windows overlap, so counts are descriptive.  Accounts with history have at least five posts and four usable gaps before the window.}\n\\label{tab:roll}\n\\end{table*}'
    return t
rep['T_ROLL']=t_roll()
def t_fixed():
    t='\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lrrr}\n\\toprule\nCoV uses posts up to & Fixed pop. & Growing pop. & N growing \\\\\n\\midrule\n'
    labs={6:'6 h after window',12:'12 h',24:'24 h',60:'60 h',120:'120 h',None:'10 February'}
    for H in (6,12,24,60,120,None):
        t+=labs[H]+' & '+fm(f"{pc1(fk(H,'fixed'))} & {pc1(fk(H,'varying'))}")+f" & {int(np.median([x[f'varying_n_H{H}'] for x in FP])):,} \\\\\n"
    t+='\\bottomrule\n\\end{tabular}\n\\caption{Median gap in points over 10 windows that start every 12 hours from 1 to 6 February, excluding the dip when CoV uses posts only up to a fixed time after the window end, for a fixed population (classified six hours after the window) and for the population classified at each horizon.}\n\\label{tab:fixed}\n\\end{table}'
    return t
rep['T_FIXED']=t_fixed()

ndk={'published':'pub','placebo_-1':'p-1','placebo_+1':'p+1','placebo_+2':'p+2','placebo_+3':'p+3'}
def t_li():
    rows=[('Published (1 Feb 17:35)','published_0201_1735','published'),('Placebo $-1$ (30 Jan 21:35)','placebo_-1','placebo_-1'),('Placebo $+1$ (3 Feb 13:35)','placebo_+1','placebo_+1'),('Placebo $+2$ (5 Feb 09:35)','placebo_+2','placebo_+2'),('Placebo $+3$ (7 Feb 05:35)','placebo_+3','placebo_+3')]
    t='\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lrrrrrr}\n\\toprule\nWindow (44 h) & Returners & Gap, original (95\\% CI) & Hist. N & Hist., deleted & Hist., kept & Hist., earlier CoV \\\\\n\\midrule\n'
    for lab,k1,k2 in rows:
        x=LI[k1+'|delete=1']; d=five[k2]
        t+=lab+' & '+f"{x['returners']:,} & "+fm(f"{pc1(x['diff'])} ({pc1(x['diff_ci'][0])} to {pc1(x['diff_ci'][1])}) & ")+f"{d['n_H']:,} & "+fm(f"{pc1(d['gap_H_fullcov'])} & {pc1(NDJ[ndk[k2]]['nodelete'])} & {pc1(d['gap_H_precov'])}")+' \\\\\n'
    t+='\\bottomrule\n\\end{tabular}\n\\caption{The original statistic for the published window and four non-overlapping 44-hour placebo windows, with the posts inside each window deleted. Entries are gaps in points between the share of irregular posters (CoV above 1) among authors who post within six hours after the window and among all classified authors in the group. Accounts with history have at least five posts and four usable gaps before the window. Hist.\\ columns are gaps among them with the original CoV after deletion, with the same window kept, and with CoV from earlier posts after deletion.}\n\\label{tab:li}\n\\end{table*}'
    return t
rep['T_LI']=t_li()
def t_auc():
    def row(lab,x): return fm(f"{lab} & {x['n']:,} & {f3(x['auc_cov'])} ({f3(x['ci'][0])} to {f3(x['ci'][1])}) & {f2(x['auc_n'])} / {f2(x['auc_recency'])} & {x['b_cov']:.2f} ({x['se_cov']:.2f}) \\\\\n")
    t='\\begin{table*}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lrrrr}\n\\toprule\nPause & Accounts & AUC, CoV (95\\% CI) & AUC, post count / recency & CoV coef. (SE) \\\\\n\\midrule\n'
    t+=row('Published window',PL['published'])+row('Real gap (3 Feb 03:00)',PL['real_gap'])
    S=lambda k:[x[k] for x in pls]
    t+=fm(f"{len(pls)} placebos, mean (range) & {min(S('n')):,} to {max(S('n')):,} & {f3(np.mean(S('auc_cov')))} ({f3(min(S('auc_cov')))} to {f3(max(S('auc_cov')))}) & {f2(min(S('auc_n')))} to {f2(max(S('auc_n')))} / {f2(min(S('auc_recency')))} to {f2(max(S('auc_recency')))} & {np.mean(S('b_cov')):.2f} ({min(S('b_cov')):.2f} to {max(S('b_cov')):.2f}) \\\\\n")
    t+='\\bottomrule\n\\end{tabular}\n\\caption{Leakage-free test: pre-pause cadence, post count and recency as predictors of posting within six hours after a pause. The pauses are the published 44-hour window, the observed three-hour dip and 26 three-hour placebos. Predictors use pre-pause posts only. The coefficient is the standardized CoV term in a logistic regression with log post count, recency and age.}\n\\label{tab:auc}\n\\end{table*}'
    return t
rep['T_AUC']=t_auc()
def t_grid():
    t='\\begin{table}[t]\n\\centering\n\\small\n\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{rrrrr}\n\\toprule\nHours & Min.\\ posts & Real gap & Published & Placebo mean (range) \\\\\n\\midrule\n'
    for hrs in (1,6,24):
        for mn in (5,10,20):
            q=G[f'posts|ret{hrs}h|min{mn}']; t+=f"{hrs} & {mn} & {f2(q['real']['auc_cov'])} & {f2(q['pub']['auc_cov'])} & {f2(q['placebo_auc_mean'])} ({f2(q['placebo_auc_min'])} to {f2(q['placebo_auc_max'])}) \\\\\n"
    t+=f"\\bottomrule\n\\end{{tabular}}\n\\caption{{CoV AUC for posting soon after the real gap and the published window, by return window (hours) and minimum posts, against {G['posts|ret6h|min5']['n_placebos']} non-overlapping placebo gaps.}}\n\\label{{tab:grid}}\n\\end{{table}}"
    return t

import sys
TPL=sys.argv[1] if len(sys.argv)>1 else 'template6.tex'; OUTF=sys.argv[2] if len(sys.argv)>2 else 'main.tex'
rep['T_GRID']=t_grid()
s=open(TPL).read()
for kk,v in rep.items():
    s=s.replace('{{'+kk+'}}',v)
left=re.findall(r'\{\{[A-Z_0-9]+\}\}',s); assert not left,left
open(OUTF,'w').write(s); json.dump(rep,open('build_values.json','w'),indent=1); print('built; keys',len(rep))
