"""
MuJoCoビジュアライズ完全ガイド
====================================

このスクリプトでは、MuJoCoでロボットモデルをビジュアライズする
様々な方法を実演します。

方法1: インタラクティブビューワー（GUI）
方法2: オフスクリーンレンダリング（画像・動画）
方法3: Matplotlibによる2Dプロット
方法4: リアルタイムプロット
"""

import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time


# ============================================================================
# 方法1: インタラクティブビューワー（最も簡単）
# ============================================================================

def method1_interactive_viewer(model_path="arm_model/two_link_arms.xml", duration=10.0):
    """
    インタラクティブな3Dビューワーでシミュレーションを表示
    
    特徴:
    - リアルタイム3D表示
    - マウスで視点操作可能
    - 最も直感的で使いやすい
    
    操作方法:
    - マウス左ドラッグ: 回転
    - マウス右ドラッグ: 移動
    - マウスホイール: ズーム
    - スペースキー: 一時停止
    - ESC: 終了
    """
    print("\n" + "="*70)
    print("方法1: インタラクティブビューワー")
    print("="*70)
    print("3Dビューワーを起動します...")
    print("マウスで視点を操作できます")
    print("ESCキーまたはウィンドウを閉じると終了します")
    print()
    
    # モデルとデータの初期化
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初期姿勢の設定
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    
    # ビューワーの起動
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        
        while viewer.is_running() and (time.time() - start_time) < duration:
            step_start = time.time()
            
            # 制御入力（正弦波）
            t = time.time() - start_time
            data.ctrl[0] = 2.0 * np.sin(2 * np.pi * 0.5 * t)
            data.ctrl[1] = 2.0 * np.sin(2 * np.pi * 0.3 * t)
            data.ctrl[2] = 2.0 * np.sin(2 * np.pi * 0.5 * t + np.pi/2)
            data.ctrl[3] = 2.0 * np.sin(2 * np.pi * 0.3 * t + np.pi/2)
            
            # シミュレーションステップ
            mujoco.mj_step(model, data)
            
            # ビューワー更新
            viewer.sync()
            
            # リアルタイム実行
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
    
    print("ビューワーを閉じました")


# ============================================================================
# 方法2: オフスクリーンレンダリング（画像・動画作成）
# ============================================================================

def method2_offscreen_rendering(model_path="arm_model/two_link_arms.xml", 
                                output_dir="./",
                                num_frames=100):
    """
    オフスクリーンレンダリングで画像や動画を作成
    
    特徴:
    - GUI不要
    - 高品質な画像・動画を生成
    - サーバー環境でも実行可能
    - カメラアングルを完全制御
    """
    print("\n" + "="*70)
    print("方法2: オフスクリーンレンダリング")
    print("="*70)
    
    # モデルとデータの初期化
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初期姿勢の設定
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
    
    # レンダラーの作成
    renderer = mujoco.Renderer(model, height=480, width=640)
    
    print("画像をレンダリング中...")
    
    # 単一フレームのレンダリング
    mujoco.mj_forward(model, data)
    renderer.update_scene(data)
    
    # 画像を取得
    pixels = renderer.render()
    
    # 画像として保存
    plt.figure(figsize=(10, 7.5))
    plt.imshow(pixels)
    plt.axis('off')
    plt.title('MuJoCo Offscreen Rendering')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/mujoco_render_single.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/mujoco_render_single.png")
    plt.close()
    
    # 複数フレームのレンダリング（動画用）
    print(f"\n{num_frames}フレームをレンダリング中...")
    frames = []
    
    for i in range(num_frames):
        t = i * model.opt.timestep
        
        # 制御入力
        data.ctrl[0] = 2.0 * np.sin(2 * np.pi * 0.5 * t)
        data.ctrl[1] = 2.0 * np.sin(2 * np.pi * 0.3 * t)
        data.ctrl[2] = 2.0 * np.sin(2 * np.pi * 0.5 * t + np.pi/2)
        data.ctrl[3] = 2.0 * np.sin(2 * np.pi * 0.3 * t + np.pi/2)
        
        # シミュレーション
        mujoco.mj_step(model, data)
        
        # レンダリング
        renderer.update_scene(data)
        pixels = renderer.render()
        frames.append(pixels.copy())
        
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{num_frames} フレーム完了")
    
    # 複数フレームを画像グリッドとして保存
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for idx, ax in enumerate(axes.flat):
        if idx < 6:
            frame_idx = idx * (num_frames // 6)
            ax.imshow(frames[frame_idx])
            ax.set_title(f'Frame {frame_idx}')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/mujoco_render_grid.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/mujoco_render_grid.png")
    plt.close()
    
    # GIFアニメーションの作成
    print("\nGIFアニメーションを作成中...")
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.axis('off')
    im = ax.imshow(frames[0])
    
    def animate(frame_idx):
        im.set_array(frames[frame_idx])
        ax.set_title(f'Frame {frame_idx}/{len(frames)}')
        return [im]
    
    anim = FuncAnimation(fig, animate, frames=len(frames), 
                        interval=50, blit=True, repeat=True)
    anim.save(f'{output_dir}/mujoco_render_animation.gif', 
              writer='pillow', fps=20)
    print(f"→ {output_dir}/mujoco_render_animation.gif")
    plt.close()
    
    # カメラアングルを変更してレンダリング
    print("\n異なるカメラアングルでレンダリング中...")
    
    # データをリセット
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
        data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    
    camera_configs = [
        {'distance': 2.0, 'azimuth': 90, 'elevation': -20, 'name': 'side'},
        {'distance': 2.5, 'azimuth': 45, 'elevation': -30, 'name': 'angle'},
        {'distance': 1.5, 'azimuth': 0, 'elevation': -90, 'name': 'top'},
        {'distance': 2.0, 'azimuth': 0, 'elevation': 0, 'name': 'front'},
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    for idx, (ax, config) in enumerate(zip(axes.flat, camera_configs)):
        # カメラ設定
        renderer.update_scene(data, camera=None)
        
        # カメラパラメータを手動設定（簡易版）
        pixels = renderer.render()
        
        ax.imshow(pixels)
        ax.set_title(f"Camera: {config['name']}")
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/mujoco_camera_views.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/mujoco_camera_views.png")
    plt.close()
    
    renderer.close()
    print("\nオフスクリーンレンダリング完了")


# ============================================================================
# 方法3: Matplotlibによる2Dプロット（詳細データ可視化）
# ============================================================================

def method3_matplotlib_plots(model_path="arm_model/two_link_arms.xml",
                             output_dir="./",
                             simulation_time=5.0):
    """
    Matplotlibで詳細なデータをプロット
    
    特徴:
    - 関節角度、速度、トルクなどの時系列データ
    - エンドエフェクタの軌跡
    - カスタマイズ可能なプロット
    """
    print("\n" + "="*70)
    print("方法3: Matplotlibによる詳細プロット")
    print("="*70)
    
    # モデルとデータの初期化
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初期姿勢の設定
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
        data.qvel[:] = model.key_qvel[0]
    
    # データ記録用
    history = {
        'time': [],
        'qpos': [],
        'qvel': [],
        'qacc': [],
        'ctrl': [],
        'agent1_ee_pos': [],
        'agent2_ee_pos': [],
    }
    
    # エンドエフェクタIDの取得
    agent1_ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent1_endeffector")
    agent2_ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent2_endeffector")
    
    # シミュレーション実行
    print("シミュレーション実行中...")
    num_steps = int(simulation_time / model.opt.timestep)
    
    for step in range(num_steps):
        t = step * model.opt.timestep
        
        # 制御入力（正弦波）
        data.ctrl[0] = 2.0 * np.sin(2 * np.pi * 0.5 * t)
        data.ctrl[1] = 2.0 * np.sin(2 * np.pi * 0.3 * t)
        data.ctrl[2] = 2.0 * np.sin(2 * np.pi * 0.5 * t + np.pi/2)
        data.ctrl[3] = 2.0 * np.sin(2 * np.pi * 0.3 * t + np.pi/2)
        
        # ステップ実行
        mujoco.mj_step(model, data)
        
        # データ記録（10ステップに1回）
        if step % 10 == 0:
            history['time'].append(t)
            history['qpos'].append(data.qpos.copy())
            history['qvel'].append(data.qvel.copy())
            history['qacc'].append(data.qacc.copy())
            history['ctrl'].append(data.ctrl.copy())
            history['agent1_ee_pos'].append(data.xpos[agent1_ee_id].copy())
            history['agent2_ee_pos'].append(data.xpos[agent2_ee_id].copy())
    
    # numpy配列に変換
    for key in history:
        history[key] = np.array(history[key])
    
    print("プロット生成中...")
    
    # プロット1: 関節角度の時系列
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    joint_names = ['Shoulder', 'Elbow', 'Shoulder', 'Elbow']
    agent_names = ['Agent1', 'Agent1', 'Agent2', 'Agent2']
    colors = ['red', 'darkred', 'blue', 'darkblue']
    
    for i, (ax, joint, agent, color) in enumerate(zip(axes.flat, joint_names, agent_names, colors)):
        ax.plot(history['time'], np.degrees(history['qpos'][:, i]), 
                color=color, linewidth=2, label='Angle')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Angle [deg]')
        ax.set_title(f'{agent} {joint} Joint Angle')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/joint_angles_timeseries.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/joint_angles_timeseries.png")
    plt.close()
    
    # プロット2: 関節角速度
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    for i, (ax, joint, agent, color) in enumerate(zip(axes.flat, joint_names, agent_names, colors)):
        ax.plot(history['time'], history['qvel'][:, i], 
                color=color, linewidth=2, label='Velocity')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Velocity [rad/s]')
        ax.set_title(f'{agent} {joint} Joint Velocity')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/joint_velocities_timeseries.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/joint_velocities_timeseries.png")
    plt.close()
    
    # プロット3: 制御入力
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    for i, (ax, joint, agent, color) in enumerate(zip(axes.flat, joint_names, agent_names, colors)):
        ax.plot(history['time'], history['ctrl'][:, i], 
                color=color, linewidth=2, label='Control')
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Torque [Nm]')
        ax.set_title(f'{agent} {joint} Control Input')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/control_inputs_timeseries.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/control_inputs_timeseries.png")
    plt.close()
    
    # プロット4: エンドエフェクタの軌跡（XY平面）
    fig, ax = plt.subplots(figsize=(12, 8))
    
    ax.plot(history['agent1_ee_pos'][:, 0], history['agent1_ee_pos'][:, 1],
            'r-', linewidth=2, alpha=0.7, label='Agent1 EE Trajectory')
    ax.plot(history['agent2_ee_pos'][:, 0], history['agent2_ee_pos'][:, 1],
            'b-', linewidth=2, alpha=0.7, label='Agent2 EE Trajectory')
    
    # 開始点と終了点
    ax.plot(history['agent1_ee_pos'][0, 0], history['agent1_ee_pos'][0, 1],
            'ro', markersize=12, label='Start')
    ax.plot(history['agent2_ee_pos'][0, 0], history['agent2_ee_pos'][0, 1],
            'bo', markersize=12)
    ax.plot(history['agent1_ee_pos'][-1, 0], history['agent1_ee_pos'][-1, 1],
            'r*', markersize=18, label='End')
    ax.plot(history['agent2_ee_pos'][-1, 0], history['agent2_ee_pos'][-1, 1],
            'b*', markersize=18)
    
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_title('End Effector Trajectories')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/ee_trajectories.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/ee_trajectories.png")
    plt.close()
    
    # プロット5: 位相平面（角度 vs 角速度）
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    for i, (ax, joint, agent, color) in enumerate(zip(axes.flat, joint_names, agent_names, colors)):
        ax.plot(np.degrees(history['qpos'][:, i]), history['qvel'][:, i],
                color=color, linewidth=2, alpha=0.7)
        ax.plot(np.degrees(history['qpos'][0, i]), history['qvel'][0, i],
                'o', color=color, markersize=10, label='Start')
        ax.plot(np.degrees(history['qpos'][-1, i]), history['qvel'][-1, i],
                '*', color=color, markersize=15, label='End')
        ax.set_xlabel('Angle [deg]')
        ax.set_ylabel('Velocity [rad/s]')
        ax.set_title(f'{agent} {joint} Phase Plot')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/phase_plots.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/phase_plots.png")
    plt.close()
    
    # プロット6: すべての情報を1つのダッシュボードに
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 関節角度
    ax1 = fig.add_subplot(gs[0, :])
    for i in range(4):
        ax1.plot(history['time'], np.degrees(history['qpos'][:, i]), 
                linewidth=2, label=f'{agent_names[i]} {joint_names[i]}')
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel('Angle [deg]')
    ax1.set_title('All Joint Angles')
    ax1.grid(True, alpha=0.3)
    ax1.legend(ncol=4)
    
    # 関節角速度
    ax2 = fig.add_subplot(gs[1, :])
    for i in range(4):
        ax2.plot(history['time'], history['qvel'][:, i], 
                linewidth=2, label=f'{agent_names[i]} {joint_names[i]}')
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Velocity [rad/s]')
    ax2.set_title('All Joint Velocities')
    ax2.grid(True, alpha=0.3)
    ax2.legend(ncol=4)
    
    # エンドエフェクタ軌跡
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(history['agent1_ee_pos'][:, 0], history['agent1_ee_pos'][:, 1],
            'r-', linewidth=2, label='Agent1')
    ax3.plot(history['agent2_ee_pos'][:, 0], history['agent2_ee_pos'][:, 1],
            'b-', linewidth=2, label='Agent2')
    ax3.set_xlabel('X [m]')
    ax3.set_ylabel('Y [m]')
    ax3.set_title('EE Trajectories (XY)')
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # エンドエフェクタZ位置
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(history['time'], history['agent1_ee_pos'][:, 2],
            'r-', linewidth=2, label='Agent1')
    ax4.plot(history['time'], history['agent2_ee_pos'][:, 2],
            'b-', linewidth=2, label='Agent2')
    ax4.set_xlabel('Time [s]')
    ax4.set_ylabel('Z [m]')
    ax4.set_title('EE Height')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    # 制御入力
    ax5 = fig.add_subplot(gs[2, 2])
    for i in range(4):
        ax5.plot(history['time'], history['ctrl'][:, i], 
                linewidth=2, label=f'{agent_names[i]} {joint_names[i]}')
    ax5.set_xlabel('Time [s]')
    ax5.set_ylabel('Torque [Nm]')
    ax5.set_title('Control Inputs')
    ax5.grid(True, alpha=0.3)
    ax5.legend(ncol=2, fontsize=8)
    
    plt.savefig(f'{output_dir}/dashboard.png', dpi=150, bbox_inches='tight')
    print(f"→ {output_dir}/dashboard.png")
    plt.close()
    
    print("\nMatplotlibプロット完了")


# ============================================================================
# 方法4: リアルタイムプロット（シミュレーション中の状態監視）
# ============================================================================

def method4_realtime_plot(model_path="arm_model/two_link_arms.xml",
                         duration=10.0):
    """
    シミュレーション中にリアルタイムでデータをプロット
    
    特徴:
    - シミュレーションとプロットを同時表示
    - デバッグに便利
    - インタラクティブな監視
    """
    print("\n" + "="*70)
    print("方法4: リアルタイムプロット")
    print("="*70)
    print("リアルタイムプロットウィンドウを開きます...")
    print("（ウィンドウを閉じると終了します）")
    
    # モデルとデータの初期化
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初期姿勢の設定
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
        data.qvel[:] = model.key_qvel[0]
    
    # プロット設定
    plt.ion()  # インタラクティブモード
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Real-time Simulation Monitoring')
    
    # データバッファ
    max_points = 500
    time_buffer = []
    qpos_buffer = [[] for _ in range(4)]
    qvel_buffer = [[] for _ in range(4)]
    ctrl_buffer = [[] for _ in range(4)]
    
    # プロット初期化
    lines_qpos = []
    lines_qvel = []
    lines_ctrl = []
    
    colors = ['red', 'darkred', 'blue', 'darkblue']
    labels = ['Agent1 Shoulder', 'Agent1 Elbow', 'Agent2 Shoulder', 'Agent2 Elbow']
    
    ax_qpos = axes[0, 0]
    ax_qvel = axes[0, 1]
    ax_ctrl = axes[1, 0]
    ax_phase = axes[1, 1]
    
    for i in range(4):
        line, = ax_qpos.plot([], [], color=colors[i], linewidth=2, label=labels[i])
        lines_qpos.append(line)
        
        line, = ax_qvel.plot([], [], color=colors[i], linewidth=2, label=labels[i])
        lines_qvel.append(line)
        
        line, = ax_ctrl.plot([], [], color=colors[i], linewidth=2, label=labels[i])
        lines_ctrl.append(line)
    
    ax_qpos.set_xlabel('Time [s]')
    ax_qpos.set_ylabel('Angle [deg]')
    ax_qpos.set_title('Joint Angles')
    ax_qpos.legend(fontsize=8)
    ax_qpos.grid(True, alpha=0.3)
    
    ax_qvel.set_xlabel('Time [s]')
    ax_qvel.set_ylabel('Velocity [rad/s]')
    ax_qvel.set_title('Joint Velocities')
    ax_qvel.legend(fontsize=8)
    ax_qvel.grid(True, alpha=0.3)
    
    ax_ctrl.set_xlabel('Time [s]')
    ax_ctrl.set_ylabel('Torque [Nm]')
    ax_ctrl.set_title('Control Inputs')
    ax_ctrl.legend(fontsize=8)
    ax_ctrl.grid(True, alpha=0.3)
    
    ax_phase.set_xlabel('Agent1 Shoulder Angle [deg]')
    ax_phase.set_ylabel('Agent1 Shoulder Velocity [rad/s]')
    ax_phase.set_title('Phase Plot (Agent1 Shoulder)')
    ax_phase.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # シミュレーションループ
    print("シミュレーション開始...")
    start_time = time.time()
    step = 0
    
    try:
        while time.time() - start_time < duration:
            t = step * model.opt.timestep
            
            # 制御入力
            data.ctrl[0] = 2.0 * np.sin(2 * np.pi * 0.5 * t)
            data.ctrl[1] = 2.0 * np.sin(2 * np.pi * 0.3 * t)
            data.ctrl[2] = 2.0 * np.sin(2 * np.pi * 0.5 * t + np.pi/2)
            data.ctrl[3] = 2.0 * np.sin(2 * np.pi * 0.3 * t + np.pi/2)
            
            # シミュレーションステップ
            mujoco.mj_step(model, data)
            step += 1
            
            # データ更新（10ステップに1回）
            if step % 10 == 0:
                time_buffer.append(t)
                for i in range(4):
                    qpos_buffer[i].append(np.degrees(data.qpos[i]))
                    qvel_buffer[i].append(data.qvel[i])
                    ctrl_buffer[i].append(data.ctrl[i])
                
                # バッファサイズ制限
                if len(time_buffer) > max_points:
                    time_buffer.pop(0)
                    for i in range(4):
                        qpos_buffer[i].pop(0)
                        qvel_buffer[i].pop(0)
                        ctrl_buffer[i].pop(0)
                
                # プロット更新
                for i in range(4):
                    lines_qpos[i].set_data(time_buffer, qpos_buffer[i])
                    lines_qvel[i].set_data(time_buffer, qvel_buffer[i])
                    lines_ctrl[i].set_data(time_buffer, ctrl_buffer[i])
                
                # 軸の範囲を自動調整
                if len(time_buffer) > 1:
                    ax_qpos.set_xlim(time_buffer[0], time_buffer[-1])
                    ax_qvel.set_xlim(time_buffer[0], time_buffer[-1])
                    ax_ctrl.set_xlim(time_buffer[0], time_buffer[-1])
                    
                    ax_qpos.set_ylim(min([min(buf) for buf in qpos_buffer if buf]) - 10,
                                     max([max(buf) for buf in qpos_buffer if buf]) + 10)
                    ax_qvel.set_ylim(min([min(buf) for buf in qvel_buffer if buf]) - 1,
                                     max([max(buf) for buf in qvel_buffer if buf]) + 1)
                    ax_ctrl.set_ylim(-3, 3)
                
                # 位相プロット更新
                ax_phase.clear()
                ax_phase.plot(qpos_buffer[0], qvel_buffer[0], 'r-', linewidth=2)
                if len(qpos_buffer[0]) > 0:
                    ax_phase.plot(qpos_buffer[0][-1], qvel_buffer[0][-1], 'ro', markersize=10)
                ax_phase.set_xlabel('Agent1 Shoulder Angle [deg]')
                ax_phase.set_ylabel('Agent1 Shoulder Velocity [rad/s]')
                ax_phase.set_title('Phase Plot (Agent1 Shoulder)')
                ax_phase.grid(True, alpha=0.3)
                
                # 描画
                plt.pause(0.001)
    
    except KeyboardInterrupt:
        print("\n中断されました")
    
    plt.ioff()
    plt.close()
    print("リアルタイムプロット終了")


# ============================================================================
# メイン実行
# ============================================================================

def main():
    """
    すべての可視化方法を実行
    """
    import sys
    
    model_path = "arm_model/two_link_arms.xml"
    # 出力ディレクトリ（カレントディレクトリ = Pythonファイルと同じ場所）
    output_dir = "./"
    
    print("\n" + "="*70)
    print("MuJoCo ビジュアライズ完全ガイド")
    print("="*70)
    print("\n実行する方法を選択してください:")
    print("  1: インタラクティブビューワー（GUI必要）")
    print("  2: オフスクリーンレンダリング（画像・動画）")
    print("  3: Matplotlibプロット（詳細データ）")
    print("  4: リアルタイムプロット（GUI必要）")
    print("  5: すべて実行（GUI不要のもののみ）")
    print()
    
    # コマンドライン引数で選択
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        # GUI環境がないので、2と3のみ実行
        choice = "5"
    
    try:
        if choice == "1":
            method1_interactive_viewer(model_path, duration=10.0)
        elif choice == "2":
            method2_offscreen_rendering(model_path, output_dir, num_frames=100)
        elif choice == "3":
            method3_matplotlib_plots(model_path, output_dir, simulation_time=5.0)
        elif choice == "4":
            method4_realtime_plot(model_path, duration=10.0)
        elif choice == "5":
            print("\nGUI不要の方法を実行します...\n")
            method2_offscreen_rendering(model_path, output_dir, num_frames=100)
            method3_matplotlib_plots(model_path, output_dir, simulation_time=5.0)
        else:
            print("無効な選択です")
    
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("完了！")
    print("="*70)


if __name__ == "__main__":
    main()