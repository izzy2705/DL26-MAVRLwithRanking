"""
interactive Streamlit interface for training and comparing feedback configurations
Launch from project root: python -m streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from vendor.mavrl.types import FeedbackType as F
from seminar.frozen_lake import Lake
from seminar.feedback_data import TYPES, NAMES, MAX_BUDGET, make_bank
from seminar.trainer import train
from seminar.evaluation import evaluate, oracle

st.set_page_config(page_title='MAVRL Ranking Lab', layout='wide')
st.title('MAVRL Ranking Lab — FrozenLake')
#st.caption('')
st.caption('All labels are simulated. Every run starts with a fresh reward encoder and Q-network.')

kl_weight = st.select_slider(
    "KL weight",
    options=[
        0.001,
        0.003,
        0.01,
        0.03,
        0.1
    ],
    value=0.003
)

td_weight = st.select_slider(
    "TD weight",
    options=[
        0.001,
        0.003,
        0.01,
        0.03,
        0.1
    ],
    value=0.01
)

@st.cache_data(show_spinner=False)
def get_bank(slippery, seed, k):
    return make_bank(Lake(slippery), seed, k)

with st.sidebar.form('configuration'):
    st.header('Feedback configuration')
    budgets = {}

    for fb in TYPES:
        enabled = st.checkbox(NAMES[fb], True, key=f'enable_{fb.value}')
        n = st.slider(f'{NAMES[fb]} budget', 0, MAX_BUDGET, 40, 5, key=f'budget_{fb.value}')
        budgets[fb] = n if enabled else 0

    k = st.slider('Trajectories per ranking', 2, 5, 3)
    seed = int(st.number_input('Seed', 0, 9999, 42))
    steps = st.slider('Optimizer steps', 50, 1500, 600, 50)
    #slippery = st.checkbox('Slippery dynamics', False)  
    slippery = False                                       
    compare = st.checkbox('Compare with pairwise conversion', True)
    submitted = st.form_submit_button('Lets gooo', type='primary')

#train new models and retain the previous run for comparison
if submitted:
    if sum(budgets.values()) == 0:
        st.error('Enable at least one feedback type with a positive budget.')
    else:
        with st.spinner('Training on CPU...'):
            try:
                lake = Lake(slippery)
                bank = get_bank(slippery, seed, k)
                results = {}
                for name, pairwise in [('Direct rankings', False)] + ([('Pairwise conversion', True)] if compare and budgets[F.RANK] else []):
                    model, history, seconds = train(lake, bank, budgets, seed, steps, pairwise, kl_weight=kl_weight, td_weight=td_weight)
                    results[name] = dict(**evaluate(lake, model), history=history, seconds=seconds)

                if 'result' in st.session_state:
                    st.session_state['previous'] = st.session_state['result']

                st.session_state['result'] = (budgets.copy(), k, seed, steps, slippery, results, oracle(lake))
            except (FloatingPointError, RuntimeError, ValueError) as err:
                st.error(f'Training failed: {err}')


def plot_result(result, tiles, ranges):
    """Display reward means, conditional standard deviations and the planned policy on shared scales."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.1), constrained_layout=True)
    for ax, key, title, cmap in zip(axes[:2], ['mean_map', 'std_map'], ['Mean reward (incoming)', 'Mean conditional std.'], ['coolwarm', 'viridis']):
        arr = result[key].reshape(4, 4)
        im = ax.imshow(arr, cmap=cmap, vmin=ranges[key][0], vmax=ranges[key][1])
        fig.colorbar(im, ax=ax, shrink=.73)
        ax.set_title(title, fontsize=9)

        for i, val in enumerate(arr.ravel()):
            ax.text(i % 4, i // 4, f'{val:.2f}' if np.isfinite(val) else '—', ha='center', va='center', fontsize=8,
                    color='black', bbox=dict(facecolor='white', alpha=.65, pad=.5, edgecolor='none'))
            
    ax = axes[2]
    ax.imshow(np.where(tiles == 'H', 0, np.where(tiles == 'G', 2, 1)).reshape(4, 4), cmap='Pastel1', vmin=0, vmax=2)
    for i, tile in enumerate(tiles):
        label = tile if tile in ('H', 'G') else '←↓→↑'[result['policy'][i]]
        ax.text(i % 4, i // 4, label, ha='center', va='center', fontsize=18)

    ax.set_title('Greedy planned policy', fontsize=9)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        
    st.pyplot(fig)
    plt.close(fig)

if 'result' not in st.session_state:
    st.info('Choose feedback budgets in the sidebar and click Lets gooo.')
else:
    used, k_used, seed_used, steps_used, slip_used, results, ref = st.session_state['result']
    st.write('Last trained configuration:', {NAMES[fb]: n for fb, n in used.items()})
    st.caption(f'Total annotation budget: {sum(used.values())} · K={k_used} · seed={seed_used} · steps={steps_used} · slippery={slip_used}')
    st.write(f"Ground-truth planning reference: success {ref['success']:.1%}, return {ref['gt_return']:.3f}")
    lake = Lake(slip_used)
    gt = lake.R[0, 0, :]
    with st.expander('Ground-truth reward on entering a tile'):
        st.table(gt.reshape(4, 4))

    previous = st.session_state.get('previous')
    comparable = list(results.values())
    if previous is not None:
        comparable.append(previous[5]['Direct rankings'])

    mean_abs = max(.01, max(float(np.nanmax(np.abs(r['mean_map']))) for r in comparable))
    std_max = max(.01, max(float(np.nanmax(r['std_map'])) for r in comparable))
    ranges = {'mean_map': (-mean_abs, mean_abs), 'std_map': (0., std_max)}
    for name, result in results.items():
        st.subheader(name)
        cols = st.columns(4)
        cols[0].metric('Success probability', f"{result['success']:.1%}")
        cols[1].metric('Failure probability', f"{result['failure']:.1%}")
        cols[2].metric('Ground-truth return', f"{result['gt_return']:.3f}")
        cols[3].metric('Training time', f"{result['seconds']:.2f} s")
        st.caption(f"Timeout probability: {result['timeout']:.1%}")
        plot_result(result, lake.tiles, ranges)
        with st.expander('Training objective'):
            st.line_chart(result['history'])

    if previous is not None:
        old_budgets, old_k, old_seed, old_steps, old_slip, old_results, _ = previous
        old = old_results['Direct rankings']
        with st.expander('Previous run (direct rankings)'):
            st.write({NAMES[fb]: n for fb, n in old_budgets.items()})
            st.caption(f'K={old_k} · seed={old_seed} · steps={old_steps} · slippery={old_slip}')
            st.write(f"Success {old['success']:.1%} · GT return {old['gt_return']:.3f}")
            if (old_k, old_seed, old_steps, old_slip) != (k_used, seed_used, steps_used, slip_used):
                st.warning('More than feedback budgets changed; this is not a controlled ablation.')

            plot_result(old, Lake(old_slip).tiles, ranges)
            
    st.caption('Heatmaps average incoming feasible transition predictions, weighted by transition probabilities. Color scales are shared across displayed runs. Standard deviation is not calibrated uncertainty. Evaluation uses the known transition model and custom true reward, for 100 steps from S.')
