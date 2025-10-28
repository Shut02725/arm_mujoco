#!/usr/bin/env python3
"""
MuJoCo 2リンクアーム - 軌道追従テスト
====================================

複数の軌道パターンで追従性能をテストします：
1. 円軌道
2. 8の字軌道
3. 直線軌道
4. ステップ応答

追従性能を評価し、詳細な可視化を行います。
"""

import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
import time


class TrajectoryGenerator:
    """軌道生成クラス"""
    
    @staticmethod
    def circular(t, center, radius, frequency):
        """
        円軌道
        
        Args:
            t: 時刻
            center: 中心角度 [rad]
            radius: 半径 [rad]
            frequency: 周波数 [Hz]
        """
        theta = 2 * np.pi * frequency * t
        return center + radius * np.array([np.sin(theta), np.cos(theta)])
    
    @staticmethod
    def figure_eight(t, center, amplitude, frequency):
        """
        8の字軌道
        
        Args:
            t: 時刻
            center: 中心角度 [rad]
            amplitude: 振幅 [rad]
            frequency: 周波数 [Hz]
        """
        theta = 2 * np.pi * frequency * t
        return center + amplitude * np.array([
            np.sin(theta),
            np.sin(2 * theta)
        ])
    
    @staticmethod
    def linear_sweep(t, start, end, duration):
        """
        直線軌道（スイープ）
        
        Args:
            t: 時刻
            start: 開始角度 [rad]
            end: 終了角度 [rad]
            duration: 継続時間 [s]
        """
        if t >= duration:
            return end
        progress = t / duration
        return start + (end - start) * progress
    
    @staticmethod
    def step_response(t, initial, final, step_time):
        """
        ステップ応答
        
        Args:
            t: 時刻
            initial: 初期角度 [rad]
            final: 最終角度 [rad]
            step_time: ステップ発生時刻 [s]
        """
        if t < step_time:
            return initial
        else:
            return final


class PDController:
    """PD制御器クラス"""
    
    def __init__(self, kp=20.0, kd=2.0):
        """
        Args:
            kp: 比例ゲイン
            kd: 微分ゲイン
        """
        self.kp = kp
        self.kd = kd
    
    def compute(self, target, current_pos, current_vel):
        """
        制御入力を計算
        
        Args:
            target: 目標角度 [rad]
            current_pos: 現在角度 [rad]
            current_vel: 現在角速度 [rad/s]
        
        Returns:
            制御トルク [Nm]
        """
        error = target - current_pos
        torque = self.kp * error - self.kd * current_vel
        return torque


def test_trajectory_tracking(trajectory_type='circular', duration=10.0, 
                             kp=20.0, kd=2.0, output_dir="./"):
    """
    軌道追従テストを実行
    
    Args:
        trajectory_type: 軌道タイプ ('circular', 'figure8', 'linear', 'step')
        duration: シミュレーション時間 [s]
        kp: 比例ゲイン
        kd: 微分ゲイン
        output_dir: 出力ディレクトリ
    """
    print(f"\n{'='*70}")
    print(f"軌道追従テスト: {trajectory_type.upper()}")
    print(f"{'='*70}")
    print(f"制御パラメータ: Kp={kp}, Kd={kd}")
    print(f"シミュレーション時間: {duration}秒")
    print()
    
    # モデル読み込み
    model = mujoco.MjModel.from_xml_path("arm_model/two_link_arms.xml")
    data = mujoco.MjData(model)
    
    # 初期姿勢設定
    if model.nkey > 0:
        data.qpos[:] = model.key_qpos[0]
        data.qvel[:] = 0
    
    # コントローラー初期化
    controller = PDController(kp=kp, kd=kd)
    
    # 軌道パラメータ設定
    if trajectory_type == 'circular':
        # 円軌道: Agent1の肩と肘を円運動
        center_shoulder = np.pi / 4  # 45度中心
        center_elbow = np.pi / 2     # 90度中心
        radius = 0.3                 # 半径
        frequency = 0.3              # 周波数
        
        def generate_target(t):
            shoulder = TrajectoryGenerator.circular(
                t, center_shoulder, radius, frequency)
            elbow = TrajectoryGenerator.circular(
                t, center_elbow, radius, frequency)
            # Agent2は固定
            return np.array([shoulder[0], elbow[0], 
                           center_shoulder, center_elbow])
    
    elif trajectory_type == 'figure8':
        # 8の字軌道
        center = np.array([np.pi/4, np.pi/2])
        amplitude = 0.25
        frequency = 0.2
        
        def generate_target(t):
            agent1 = TrajectoryGenerator.figure_eight(
                t, center, amplitude, frequency)
            return np.array([agent1[0], agent1[1], 
                           center[0], center[1]])
    
    elif trajectory_type == 'linear':
        # 直線軌道（スイープ）
        start = np.array([0.0, np.pi/4])
        end = np.array([np.pi/2, np.pi/2])
        
        def generate_target(t):
            agent1 = TrajectoryGenerator.linear_sweep(t, start, end, duration)
            return np.array([agent1[0], agent1[1], 
                           np.pi/4, np.pi/2])
    
    elif trajectory_type == 'step':
        # ステップ応答
        initial = np.array([np.pi/4, np.pi/2])
        final = np.array([np.pi/3, np.pi/3])
        step_time = 2.0
        
        def generate_target(t):
            agent1 = TrajectoryGenerator.step_response(
                t, initial, final, step_time)
            return np.array([agent1[0], agent1[1], 
                           np.pi/4, np.pi/2])
    
    # データ記録
    history = {
        'time': [],
        'qpos': [],
        'qvel': [],
        'target': [],
        'error': [],
        'ctrl': [],
        'agent1_ee': [],
        'agent2_ee': []
    }
    
    # エンドエフェクタID
    ee1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 
                               "agent1_endeffector")
    ee2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 
                               "agent2_endeffector")
    
    # シミュレーション実行
    num_steps = int(duration / model.opt.timestep)
    print("シミュレーション実行中...")
    start_time = time.time()
    
    for step in range(num_steps):
        t = step * model.opt.timestep
        
        # 目標軌道生成
        target = generate_target(t)
        
        # PD制御
        data.ctrl[:] = controller.compute(target, data.qpos, data.qvel)
        
        # シミュレーションステップ
        mujoco.mj_step(model, data)
        
        # データ記録（5ステップに1回）
        if step % 5 == 0:
            error = target - data.qpos
            history['time'].append(t)
            history['qpos'].append(data.qpos.copy())
            history['qvel'].append(data.qvel.copy())
            history['target'].append(target.copy())
            history['error'].append(error.copy())
            history['ctrl'].append(data.ctrl.copy())
            history['agent1_ee'].append(data.xpos[ee1_id].copy())
            history['agent2_ee'].append(data.xpos[ee2_id].copy())
        
        # 進捗表示
        if (step + 1) % (num_steps // 10) == 0:
            progress = (step + 1) / num_steps * 100
            error_norm = np.linalg.norm(target - data.qpos)
            print(f"  進捗: {progress:5.1f}% | 時刻: {t:5.2f}s | 誤差: {error_norm:.4f} rad")
    
    elapsed = time.time() - start_time
    print(f"\n✓ シミュレーション完了: {elapsed:.2f}秒")
    print(f"  リアルタイム係数: {duration/elapsed:.1f}x")
    
    # numpy配列に変換
    for key in history:
        history[key] = np.array(history[key])
    
    # 性能評価
    evaluate_performance(history, trajectory_type)
    
    # 可視化
    visualize_tracking_results(history, trajectory_type, output_dir)
    
    return history


def evaluate_performance(history, trajectory_type):
    """追従性能を評価"""
    print(f"\n{'='*70}")
    print("追従性能評価")
    print(f"{'='*70}")
    
    # 各関節の誤差統計
    joint_names = ['Agent1 Shoulder', 'Agent1 Elbow', 
                   'Agent2 Shoulder', 'Agent2 Elbow']
    
    print("\n各関節の追従誤差 [deg]:")
    print(f"{'関節':<20} {'平均':<12} {'最大':<12} {'RMS':<12} {'最終':<12}")
    print("-" * 70)
    
    for i, name in enumerate(joint_names):
        errors_deg = np.degrees(history['error'][:, i])
        mean_error = np.mean(np.abs(errors_deg))
        max_error = np.max(np.abs(errors_deg))
        rms_error = np.sqrt(np.mean(errors_deg**2))
        final_error = np.abs(errors_deg[-1])
        
        print(f"{name:<20} {mean_error:>10.3f}° {max_error:>10.3f}° "
              f"{rms_error:>10.3f}° {final_error:>10.3f}°")
    
    # 全体誤差
    total_error = np.linalg.norm(history['error'], axis=1)
    print(f"\n全体追従誤差:")
    print(f"  平均: {np.mean(total_error):.4f} rad ({np.degrees(np.mean(total_error)):.2f}°)")
    print(f"  最大: {np.max(total_error):.4f} rad ({np.degrees(np.max(total_error)):.2f}°)")
    print(f"  RMS:  {np.sqrt(np.mean(total_error**2)):.4f} rad ({np.degrees(np.sqrt(np.mean(total_error**2))):.2f}°)")
    print(f"  最終: {total_error[-1]:.4f} rad ({np.degrees(total_error[-1]):.2f}°)")
    
    # 整定時間（誤差が5%以内に収まる時間）
    threshold = 0.05 * np.max(total_error)
    settling_idx = np.where(total_error < threshold)[0]
    if len(settling_idx) > 0:
        settling_time = history['time'][settling_idx[0]]
        print(f"\n整定時間（5%基準）: {settling_time:.2f}秒")
    
    # 制御入力の統計
    print(f"\n制御入力 [Nm]:")
    print(f"  最大トルク: {np.max(np.abs(history['ctrl'])):.2f} Nm")
    print(f"  平均トルク: {np.mean(np.abs(history['ctrl'])):.2f} Nm")


def visualize_tracking_results(history, trajectory_type, output_dir):
    """追従結果を可視化"""
    print(f"\n{'='*70}")
    print("可視化生成中...")
    print(f"{'='*70}")
    
    joint_names = ['Agent1 Shoulder', 'Agent1 Elbow', 
                   'Agent2 Shoulder', 'Agent2 Elbow']
    colors = ['red', 'darkred', 'blue', 'darkblue']
    
    # プロット1: 追従性能（4関節）
    print("1. 追従性能プロット...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    for i, (ax, name, color) in enumerate(zip(axes.flat, joint_names, colors)):
        # 目標値と実際の値
        ax.plot(history['time'], np.degrees(history['target'][:, i]), 
                'k--', linewidth=2, label='Target', alpha=0.7)
        ax.plot(history['time'], np.degrees(history['qpos'][:, i]), 
                color=color, linewidth=2.5, label='Actual')
        
        ax.set_xlabel('Time [s]', fontsize=11)
        ax.set_ylabel('Angle [deg]', fontsize=11)
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Trajectory Tracking Performance - {trajectory_type.upper()}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/tracking_{trajectory_type}_performance.png', 
                dpi=150, bbox_inches='tight')
    print(f"   → tracking_{trajectory_type}_performance.png")
    plt.close()
    
    # プロット2: 追従誤差
    print("2. 追従誤差プロット...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 各関節の誤差
    for i, (name, color) in enumerate(zip(joint_names, colors)):
        ax1.plot(history['time'], np.degrees(history['error'][:, i]), 
                color=color, linewidth=2, label=name, alpha=0.8)
    
    ax1.set_xlabel('Time [s]', fontsize=11)
    ax1.set_ylabel('Tracking Error [deg]', fontsize=11)
    ax1.set_title('Joint Tracking Errors', fontsize=12, fontweight='bold')
    ax1.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.3)
    ax1.legend(fontsize=10, ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # 全体誤差ノルム
    total_error = np.linalg.norm(history['error'], axis=1)
    ax2.plot(history['time'], total_error, 'purple', linewidth=2.5)
    ax2.fill_between(history['time'], 0, total_error, alpha=0.3, color='purple')
    ax2.set_xlabel('Time [s]', fontsize=11)
    ax2.set_ylabel('Total Error Norm [rad]', fontsize=11)
    ax2.set_title('Total Tracking Error', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/tracking_{trajectory_type}_error.png', 
                dpi=150, bbox_inches='tight')
    print(f"   → tracking_{trajectory_type}_error.png")
    plt.close()
    
    # プロット3: 位相平面（Agent1 肩関節）
    print("3. 位相平面プロット...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 目標軌道の位相平面
    target_vel = np.gradient(history['target'][:, 0], history['time'])
    ax1.plot(np.degrees(history['target'][:, 0]), target_vel, 
             'k--', linewidth=2, alpha=0.7, label='Target')
    ax1.plot(np.degrees(history['qpos'][:, 0]), history['qvel'][:, 0], 
             'red', linewidth=2, label='Actual')
    ax1.plot(np.degrees(history['qpos'][0, 0]), history['qvel'][0, 0], 
             'go', markersize=12, label='Start')
    ax1.plot(np.degrees(history['qpos'][-1, 0]), history['qvel'][-1, 0], 
             'r*', markersize=15, label='End')
    ax1.set_xlabel('Angle [deg]', fontsize=11)
    ax1.set_ylabel('Velocity [rad/s]', fontsize=11)
    ax1.set_title('Phase Plot - Agent1 Shoulder', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Agent1 肘関節
    target_vel_elbow = np.gradient(history['target'][:, 1], history['time'])
    ax2.plot(np.degrees(history['target'][:, 1]), target_vel_elbow, 
             'k--', linewidth=2, alpha=0.7, label='Target')
    ax2.plot(np.degrees(history['qpos'][:, 1]), history['qvel'][:, 1], 
             'darkred', linewidth=2, label='Actual')
    ax2.plot(np.degrees(history['qpos'][0, 1]), history['qvel'][0, 1], 
             'go', markersize=12, label='Start')
    ax2.plot(np.degrees(history['qpos'][-1, 1]), history['qvel'][-1, 1], 
             'r*', markersize=15, label='End')
    ax2.set_xlabel('Angle [deg]', fontsize=11)
    ax2.set_ylabel('Velocity [rad/s]', fontsize=11)
    ax2.set_title('Phase Plot - Agent1 Elbow', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/tracking_{trajectory_type}_phase.png', 
                dpi=150, bbox_inches='tight')
    print(f"   → tracking_{trajectory_type}_phase.png")
    plt.close()
    
    # プロット4: 制御入力
    print("4. 制御入力プロット...")
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for i, (name, color) in enumerate(zip(joint_names, colors)):
        ax.plot(history['time'], history['ctrl'][:, i], 
                color=color, linewidth=2, label=name, alpha=0.8)
    
    ax.set_xlabel('Time [s]', fontsize=11)
    ax.set_ylabel('Control Torque [Nm]', fontsize=11)
    ax.set_title('Control Inputs', fontsize=12, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.3)
    ax.legend(fontsize=10, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/tracking_{trajectory_type}_control.png', 
                dpi=150, bbox_inches='tight')
    print(f"   → tracking_{trajectory_type}_control.png")
    plt.close()
    
    # プロット5: ダッシュボード（統合表示）
    print("5. ダッシュボード作成...")
    create_dashboard(history, trajectory_type, output_dir)
    
    print()


def create_dashboard(history, trajectory_type, output_dir):
    """統合ダッシュボード作成"""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    joint_names = ['A1 Shoulder', 'A1 Elbow', 'A2 Shoulder', 'A2 Elbow']
    colors = ['red', 'darkred', 'blue', 'darkblue']
    
    # 1. 追従性能（Agent1 肩）
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(history['time'], np.degrees(history['target'][:, 0]), 
             'k--', linewidth=2, label='Target')
    ax1.plot(history['time'], np.degrees(history['qpos'][:, 0]), 
             'red', linewidth=2, label='Actual')
    ax1.set_ylabel('Angle [deg]')
    ax1.set_title('Agent1 Shoulder Tracking', fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. 追従性能（Agent1 肘）
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(history['time'], np.degrees(history['target'][:, 1]), 
             'k--', linewidth=2, label='Target')
    ax2.plot(history['time'], np.degrees(history['qpos'][:, 1]), 
             'darkred', linewidth=2, label='Actual')
    ax2.set_ylabel('Angle [deg]')
    ax2.set_title('Agent1 Elbow Tracking', fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 3. 全体誤差
    ax3 = fig.add_subplot(gs[0, 2])
    total_error = np.linalg.norm(history['error'], axis=1)
    ax3.plot(history['time'], total_error, 'purple', linewidth=2)
    ax3.fill_between(history['time'], 0, total_error, alpha=0.3, color='purple')
    ax3.set_ylabel('Error [rad]')
    ax3.set_title('Total Tracking Error', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. 各関節誤差
    ax4 = fig.add_subplot(gs[1, :2])
    for i, (name, color) in enumerate(zip(joint_names, colors)):
        ax4.plot(history['time'], np.degrees(history['error'][:, i]), 
                color=color, linewidth=2, label=name)
    ax4.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.3)
    ax4.set_xlabel('Time [s]')
    ax4.set_ylabel('Error [deg]')
    ax4.set_title('Joint Tracking Errors', fontweight='bold')
    ax4.legend(fontsize=9, ncol=4)
    ax4.grid(True, alpha=0.3)
    
    # 5. 位相平面
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(np.degrees(history['qpos'][:, 0]), history['qvel'][:, 0], 
             'red', linewidth=2, alpha=0.7)
    ax5.plot(np.degrees(history['qpos'][0, 0]), history['qvel'][0, 0], 
             'go', markersize=10)
    ax5.set_xlabel('Angle [deg]')
    ax5.set_ylabel('Velocity [rad/s]')
    ax5.set_title('Phase Plot (A1 Shoulder)', fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. 制御入力
    ax6 = fig.add_subplot(gs[2, :])
    for i, (name, color) in enumerate(zip(joint_names, colors)):
        ax6.plot(history['time'], history['ctrl'][:, i], 
                color=color, linewidth=2, label=name)
    ax6.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.3)
    ax6.set_xlabel('Time [s]')
    ax6.set_ylabel('Torque [Nm]')
    ax6.set_title('Control Inputs', fontweight='bold')
    ax6.legend(fontsize=9, ncol=4)
    ax6.grid(True, alpha=0.3)
    
    plt.suptitle(f'Trajectory Tracking Dashboard - {trajectory_type.upper()}', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(f'{output_dir}/tracking_{trajectory_type}_dashboard.png', 
                dpi=150, bbox_inches='tight')
    print(f"   → tracking_{trajectory_type}_dashboard.png")
    plt.close()


def compare_trajectories(duration=10.0, output_dir="./"):
    """複数の軌道を比較"""
    print(f"\n{'█'*70}")
    print("█" + " "*68 + "█")
    print("█" + "  軌道追従テスト - 複数軌道比較".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    trajectories = ['circular', 'figure8', 'step', 'linear']
    results = {}
    
    for traj in trajectories:
        history = test_trajectory_tracking(
            trajectory_type=traj,
            duration=duration,
            kp=20.0,
            kd=2.0,
            output_dir=output_dir
        )
        results[traj] = history
    
    # 比較プロット作成
    print(f"\n{'='*70}")
    print("比較プロット作成中...")
    print(f"{'='*70}")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    for idx, (traj, ax) in enumerate(zip(trajectories, axes.flat)):
        history = results[traj]
        total_error = np.linalg.norm(history['error'], axis=1)
        
        ax.plot(history['time'], total_error, linewidth=2.5)
        ax.fill_between(history['time'], 0, total_error, alpha=0.3)
        ax.set_xlabel('Time [s]', fontsize=11)
        ax.set_ylabel('Total Error [rad]', fontsize=11)
        ax.set_title(f'{traj.upper()} Trajectory', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 統計情報を追加
        mean_err = np.mean(total_error)
        max_err = np.max(total_error)
        final_err = total_error[-1]
        text = f'Mean: {mean_err:.4f}\nMax: {max_err:.4f}\nFinal: {final_err:.4f}'
        ax.text(0.02, 0.98, text, transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=9)
    
    plt.suptitle('Trajectory Tracking Error Comparison', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/tracking_comparison.png', 
                dpi=150, bbox_inches='tight')
    print(f"   → tracking_comparison.png")
    plt.close()
    
    print(f"\n{'='*70}")
    print("✓ すべての軌道追従テスト完了")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # 出力ディレクトリ（カレントディレクトリ = Pythonファイルと同じ場所）
    output_dir = "./"
    
    # 個別テスト（コメントアウトを外して使用）
    # test_trajectory_tracking('circular', duration=10.0, output_dir=output_dir)
    # test_trajectory_tracking('figure8', duration=10.0, output_dir=output_dir)
    # test_trajectory_tracking('step', duration=5.0, output_dir=output_dir)
    # test_trajectory_tracking('linear', duration=8.0, output_dir=output_dir)
    
    # すべての軌道を比較
    compare_trajectories(duration=10.0, output_dir=output_dir)