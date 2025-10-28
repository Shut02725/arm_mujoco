#!/usr/bin/env python3
"""
MuJoCo 2リンクアーム - シンプルな完全テストスクリプト
======================================================

このスクリプト1つで以下ができます：
1. モデルの読み込みとパラメータ確認
2. 基本的なシミュレーション
3. データの可視化（複数の方法）

使用方法:
    python3 simple_mujoco_test.py
"""

import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time


def test_model_loading():
    """
    テスト1: モデルの読み込みと基本情報の確認
    """
    print("="*70)
    print("テスト1: モデル読み込み")
    print("="*70)
    
    # モデル読み込み
    model = mujoco.MjModel.from_xml_path("arm_model/two_link_arms.xml")
    data = mujoco.MjData(model)
    
    # 初期姿勢設定
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
        data.qvel[:] = model.key_qvel[0]
    
    # 順運動学の計算
    mujoco.mj_forward(model, data)
    
    # 基本情報表示
    print(f"✓ モデル読み込み成功: two_link_arms.xml")
    print(f"  - 関節数: {model.njnt}")
    print(f"  - 自由度: {model.nv}")
    print(f"  - アクチュエータ数: {model.nu}")
    print(f"  - ボディ数: {model.nbody}")
    print()
    
    # 初期状態
    print("初期状態:")
    print(f"  - 関節角度 [deg]: {np.degrees(data.qpos).round(1)}")
    print(f"  - 関節角速度 [rad/s]: {data.qvel.round(3)}")
    print()
    
    # パラメータ確認（Pythonコードと一致するか）
    print("モデルパラメータ:")
    for i in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        mass = model.body_mass[i]
        inertia = model.body_inertia[i]
        if mass > 0.1 and 'link' in body_name:
            print(f"  {body_name}:")
            print(f"    質量: {mass:.2f} kg")
            print(f"    慣性: {inertia[0]:.4f} kg·m²")
    print()
    
    return model, data


def test_simulation():
    """
    テスト2: 基本的なシミュレーション実行
    """
    print("="*70)
    print("テスト2: シミュレーション実行")
    print("="*70)
    
    model, data = test_model_loading()
    
    # シミュレーション設定
    duration = 5.0  # 秒
    num_steps = int(duration / model.opt.timestep)
    
    # データ記録
    history = {
        'time': [],
        'qpos': [],
        'qvel': [],
        'ctrl': [],
        'agent1_ee': [],
        'agent2_ee': []
    }
    
    # エンドエフェクタID
    ee1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent1_endeffector")
    ee2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent2_endeffector")
    
    print(f"シミュレーション実行: {duration}秒間、{num_steps}ステップ")
    print()
    
    # シミュレーション実行
    start_time = time.time()
    
    for step in range(num_steps):
        t = step * model.opt.timestep
        
        # 制御入力: 正弦波トルク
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
            history['ctrl'].append(data.ctrl.copy())
            history['agent1_ee'].append(data.xpos[ee1_id].copy())
            history['agent2_ee'].append(data.xpos[ee2_id].copy())
        
        # 進捗表示
        if (step + 1) % (num_steps // 10) == 0:
            progress = (step + 1) / num_steps * 100
            print(f"  進捗: {progress:.0f}% (t={t:.2f}s, q1={np.degrees(data.qpos[0]):.1f}°)")
    
    elapsed = time.time() - start_time
    print()
    print(f"✓ シミュレーション完了: {elapsed:.2f}秒")
    print(f"  リアルタイム係数: {duration/elapsed:.1f}x")
    print()
    
    # numpy配列に変換
    for key in history:
        history[key] = np.array(history[key])
    
    return model, data, history


def visualize_basic_plots(history, output_dir="./"):
    """
    テスト3: 基本的なプロット作成
    """
    print("="*70)
    print("テスト3: データ可視化")
    print("="*70)
    
    # プロット1: 関節角度
    print("1. 関節角度のプロット...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    joint_names = ['Shoulder', 'Elbow', 'Shoulder', 'Elbow']
    agent_names = ['Agent1', 'Agent1', 'Agent2', 'Agent2']
    colors = ['red', 'darkred', 'blue', 'darkblue']
    
    for i, (ax, joint, agent, color) in enumerate(zip(axes.flat, joint_names, agent_names, colors)):
        ax.plot(history['time'], np.degrees(history['qpos'][:, i]), 
                color=color, linewidth=2.5)
        ax.set_xlabel('Time [s]', fontsize=11)
        ax.set_ylabel('Angle [deg]', fontsize=11)
        ax.set_title(f'{agent} {joint}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_joint_angles.png', dpi=150, bbox_inches='tight')
    print(f"   → test_joint_angles.png")
    plt.close()
    
    # プロット2: エンドエフェクタ軌跡
    print("2. エンドエフェクタ軌跡のプロット...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # XY平面
    ax1.plot(history['agent1_ee'][:, 0], history['agent1_ee'][:, 1],
             'r-', linewidth=2.5, alpha=0.7, label='Agent1')
    ax1.plot(history['agent2_ee'][:, 0], history['agent2_ee'][:, 1],
             'b-', linewidth=2.5, alpha=0.7, label='Agent2')
    ax1.plot(history['agent1_ee'][0, 0], history['agent1_ee'][0, 1],
             'ro', markersize=12, label='Start')
    ax1.plot(history['agent2_ee'][0, 0], history['agent2_ee'][0, 1],
             'bo', markersize=12)
    ax1.set_xlabel('X [m]', fontsize=11)
    ax1.set_ylabel('Y [m]', fontsize=11)
    ax1.set_title('End Effector Trajectories (XY)', fontsize=12, fontweight='bold')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 時系列
    ax2.plot(history['time'], history['agent1_ee'][:, 0], 'r-', linewidth=2, label='Agent1 X')
    ax2.plot(history['time'], history['agent1_ee'][:, 1], 'r--', linewidth=2, label='Agent1 Y')
    ax2.plot(history['time'], history['agent2_ee'][:, 0], 'b-', linewidth=2, label='Agent2 X')
    ax2.plot(history['time'], history['agent2_ee'][:, 1], 'b--', linewidth=2, label='Agent2 Y')
    ax2.set_xlabel('Time [s]', fontsize=11)
    ax2.set_ylabel('Position [m]', fontsize=11)
    ax2.set_title('End Effector Position vs Time', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_ee_trajectory.png', dpi=150, bbox_inches='tight')
    print(f"   → test_ee_trajectory.png")
    plt.close()
    
    # プロット3: 制御入力と速度
    print("3. 制御入力と速度のプロット...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 制御入力
    for i in range(4):
        ax1.plot(history['time'], history['ctrl'][:, i], 
                linewidth=2, label=f'{agent_names[i]} {joint_names[i]}', 
                color=colors[i])
    ax1.set_xlabel('Time [s]', fontsize=11)
    ax1.set_ylabel('Control Torque [Nm]', fontsize=11)
    ax1.set_title('Control Inputs', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9, ncol=2)
    
    # 速度
    for i in range(4):
        ax2.plot(history['time'], history['qvel'][:, i], 
                linewidth=2, label=f'{agent_names[i]} {joint_names[i]}',
                color=colors[i])
    ax2.set_xlabel('Time [s]', fontsize=11)
    ax2.set_ylabel('Joint Velocity [rad/s]', fontsize=11)
    ax2.set_title('Joint Velocities', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, ncol=2)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/test_control_velocity.png', dpi=150, bbox_inches='tight')
    print(f"   → test_control_velocity.png")
    plt.close()
    
    print()


def create_animation(history, output_dir="./"):
    """
    テスト4: アニメーション作成
    """
    print("="*70)
    print("テスト4: アニメーション作成")
    print("="*70)
    print("GIFアニメーション作成中...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 左: アーム構造
    ax1.set_xlim(-1.0, 1.0)
    ax1.set_ylim(-0.6, 0.6)
    ax1.set_aspect('equal')
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.set_title('2-Link Arms')
    ax1.grid(True, alpha=0.3)
    
    # プロット要素の初期化
    line1, = ax1.plot([], [], 'r-', linewidth=8, label='Agent1')
    line2, = ax1.plot([], [], 'b-', linewidth=8, label='Agent2')
    point1, = ax1.plot([], [], 'ro', markersize=15)
    point2, = ax1.plot([], [], 'bo', markersize=15)
    trail1, = ax1.plot([], [], 'r--', linewidth=1, alpha=0.4)
    trail2, = ax1.plot([], [], 'b--', linewidth=1, alpha=0.4)
    ax1.legend()
    
    # 右: 関節角度の時系列
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Angle [deg]')
    ax2.set_title('Joint Angles')
    ax2.grid(True, alpha=0.3)
    
    lines_angle = []
    colors = ['red', 'darkred', 'blue', 'darkblue']
    labels = ['A1 Shoulder', 'A1 Elbow', 'A2 Shoulder', 'A2 Elbow']
    for i in range(4):
        line, = ax2.plot([], [], color=colors[i], linewidth=2, label=labels[i])
        lines_angle.append(line)
    ax2.legend(fontsize=9, ncol=2)
    
    time_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes,
                         verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    def init():
        return [line1, line2, point1, point2, trail1, trail2, time_text] + lines_angle
    
    def animate(frame):
        # Agent1のアーム構造（簡易版：ベース→エンドエフェクタ）
        ee1 = history['agent1_ee'][frame]
        ee2 = history['agent2_ee'][frame]
        
        # 簡易的にベースからエンドエフェクタへの線を描画
        line1.set_data([-0.5, ee1[0]], [0, ee1[1]])
        line2.set_data([0.5, ee2[0]], [0, ee2[1]])
        
        point1.set_data([ee1[0]], [ee1[1]])
        point2.set_data([ee2[0]], [ee2[1]])
        
        # 軌跡
        trail_length = min(30, frame)
        if frame > 0:
            trail1.set_data(history['agent1_ee'][frame-trail_length:frame+1, 0],
                           history['agent1_ee'][frame-trail_length:frame+1, 1])
            trail2.set_data(history['agent2_ee'][frame-trail_length:frame+1, 0],
                           history['agent2_ee'][frame-trail_length:frame+1, 1])
        
        # 時刻表示
        time_text.set_text(f'Time: {history["time"][frame]:.2f} s')
        
        # 関節角度プロット
        for i in range(4):
            lines_angle[i].set_data(history['time'][:frame+1], 
                                   np.degrees(history['qpos'][:frame+1, i]))
        
        ax2.set_xlim(0, history['time'][min(frame+10, len(history['time'])-1)])
        ax2.set_ylim(0, 120)
        
        return [line1, line2, point1, point2, trail1, trail2, time_text] + lines_angle
    
    # アニメーション作成（フレーム数を減らして高速化）
    frame_skip = 2
    frames = range(0, len(history['time']), frame_skip)
    
    anim = FuncAnimation(fig, animate, init_func=init, frames=frames,
                        interval=50, blit=True, repeat=True)
    
    anim.save(f'{output_dir}/test_animation.gif', writer='pillow', fps=20)
    print(f"   → test_animation.gif ({len(frames)}フレーム)")
    plt.close()
    print()


def run_all_tests():
    """
    すべてのテストを実行
    """
    # 出力ディレクトリ（カレントディレクトリ = Pythonファイルと同じ場所）
    output_dir = "./"
    
    print("\n")
    print("█" * 70)
    print("█" + " " * 68 + "█")
    print("█" + "  MuJoCo 2リンクアーム - 完全テストスイート".center(68) + "█")
    print("█" + " " * 68 + "█")
    print("█" * 70)
    print()
    
    try:
        # テスト1: モデル読み込み
        model, data = test_model_loading()
        
        # テスト2: シミュレーション
        model, data, history = test_simulation()
        
        # テスト3: 可視化
        visualize_basic_plots(history, output_dir)
        
        # テスト4: アニメーション
        create_animation(history, output_dir)
        
        # 結果サマリー
        print("="*70)
        print("テスト完了サマリー")
        print("="*70)
        print("✓ すべてのテストが正常に完了しました")
        print()
        print("生成されたファイル:")
        print("  1. test_joint_angles.png      - 関節角度の時系列")
        print("  2. test_ee_trajectory.png     - エンドエフェクタ軌跡")
        print("  3. test_control_velocity.png  - 制御入力と速度")
        print("  4. test_animation.gif         - アニメーション")
        print()
        print("最終状態:")
        print(f"  - シミュレーション時間: {history['time'][-1]:.2f}秒")
        print(f"  - 最終関節角度 [deg]: {np.degrees(data.qpos).round(1)}")
        print(f"  - Agent1 EE位置: [{data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'agent1_endeffector')][0]:.3f}, "
              f"{data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'agent1_endeffector')][1]:.3f}] m")
        print()
        print("="*70)
        
    except Exception as e:
        print()
        print("❌ エラーが発生しました:")
        print(f"   {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()