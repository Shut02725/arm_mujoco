import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

def get_link_positions(model, data, agent_name):
    """
    指定されたエージェントのリンク位置を取得
    """
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{agent_name}_base")
    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{agent_name}_shoulder_link")
    elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{agent_name}_elbow_link")
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{agent_name}_endeffector")
    
    base_pos = data.xpos[base_id]
    shoulder_pos = data.xpos[shoulder_id]
    elbow_pos = data.xpos[elbow_id]
    ee_pos = data.xpos[ee_id]
    
    return base_pos, shoulder_pos, elbow_pos, ee_pos


def plot_arm_static(model, data, title="2-Link Arms"):
    """
    アームの静的な姿勢を2Dプロット
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Agent1の位置取得
    base1, shoulder1, elbow1, ee1 = get_link_positions(model, data, "agent1")
    
    # Agent2の位置取得
    base2, shoulder2, elbow2, ee2 = get_link_positions(model, data, "agent2")
    
    # Agent1の描画（赤系）
    ax.plot([base1[0], elbow1[0]], [base1[1], elbow1[1]], 'r-', linewidth=8, label='Agent1 Shoulder')
    ax.plot([elbow1[0], ee1[0]], [elbow1[1], ee1[1]], 'darkred', linewidth=6, label='Agent1 Elbow')
    ax.plot(base1[0], base1[1], 'ro', markersize=15, label='Agent1 Base')
    ax.plot(elbow1[0], elbow1[1], 'ro', markersize=12)
    ax.plot(ee1[0], ee1[1], 'r*', markersize=20, label='Agent1 End Effector')
    
    # Agent2の描画（青系）
    ax.plot([base2[0], elbow2[0]], [base2[1], elbow2[1]], 'b-', linewidth=8, label='Agent2 Shoulder')
    ax.plot([elbow2[0], ee2[0]], [elbow2[1], ee2[1]], 'darkblue', linewidth=6, label='Agent2 Elbow')
    ax.plot(base2[0], base2[1], 'bo', markersize=15, label='Agent2 Base')
    ax.plot(elbow2[0], elbow2[1], 'bo', markersize=12)
    ax.plot(ee2[0], ee2[1], 'b*', markersize=20, label='Agent2 End Effector')
    
    # 関節角度の表示
    q_deg = np.degrees(data.qpos)
    textstr = f'Joint Angles [deg]:\n'
    textstr += f'Agent1: Shoulder={q_deg[0]:.1f}°, Elbow={q_deg[1]:.1f}°\n'
    textstr += f'Agent2: Shoulder={q_deg[2]:.1f}°, Elbow={q_deg[3]:.1f}°'
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.8, 0.8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_title(title)
    
    return fig, ax


def animate_arm_simulation(model, data, simulation_steps=500, control_func=None):
    """
    アームの動きをアニメーション
    
    Args:
        model: MuJoCo model
        data: MuJoCo data
        simulation_steps: シミュレーションステップ数
        control_func: 制御入力を計算する関数 control_func(t, data) -> ctrl
    """
    # データ保存用
    history = {
        'agent1_base': [], 'agent1_elbow': [], 'agent1_ee': [],
        'agent2_base': [], 'agent2_elbow': [], 'agent2_ee': [],
        'time': [], 'qpos': []
    }
    
    # シミュレーション実行
    print("シミュレーション実行中...")
    for step in range(simulation_steps):
        t = step * model.opt.timestep
        
        # 制御入力
        if control_func is not None:
            data.ctrl[:] = control_func(t, data)
        else:
            data.ctrl[:] = 0.0
        
        # ステップ実行
        mujoco.mj_step(model, data)
        
        # データ保存（10ステップに1回）
        if step % 10 == 0:
            base1, shoulder1, elbow1, ee1 = get_link_positions(model, data, "agent1")
            base2, shoulder2, elbow2, ee2 = get_link_positions(model, data, "agent2")
            
            history['agent1_base'].append(base1.copy())
            history['agent1_elbow'].append(elbow1.copy())
            history['agent1_ee'].append(ee1.copy())
            history['agent2_base'].append(base2.copy())
            history['agent2_elbow'].append(elbow2.copy())
            history['agent2_ee'].append(ee2.copy())
            history['time'].append(t)
            history['qpos'].append(data.qpos.copy())
    
    print("アニメーション生成中...")
    
    # アニメーション作成
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.8, 0.8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_title('2-Link Arms Animation')
    
    # プロット要素
    line1_shoulder, = ax.plot([], [], 'r-', linewidth=8, label='Agent1')
    line1_elbow, = ax.plot([], [], 'darkred', linewidth=6)
    point1_base, = ax.plot([], [], 'ro', markersize=15)
    point1_elbow, = ax.plot([], [], 'ro', markersize=12)
    point1_ee, = ax.plot([], [], 'r*', markersize=20)
    
    line2_shoulder, = ax.plot([], [], 'b-', linewidth=8, label='Agent2')
    line2_elbow, = ax.plot([], [], 'darkblue', linewidth=6)
    point2_base, = ax.plot([], [], 'bo', markersize=15)
    point2_elbow, = ax.plot([], [], 'bo', markersize=12)
    point2_ee, = ax.plot([], [], 'b*', markersize=20)
    
    # 軌跡
    trail1, = ax.plot([], [], 'r--', linewidth=1, alpha=0.5)
    trail2, = ax.plot([], [], 'b--', linewidth=1, alpha=0.5)
    
    time_text = ax.text(0.02, 0.02, '', transform=ax.transAxes)
    angle_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                         verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.legend()
    
    def init():
        return (line1_shoulder, line1_elbow, point1_base, point1_elbow, point1_ee,
                line2_shoulder, line2_elbow, point2_base, point2_elbow, point2_ee,
                trail1, trail2, time_text, angle_text)
    
    def animate(frame):
        # Agent1
        base1 = history['agent1_base'][frame]
        elbow1 = history['agent1_elbow'][frame]
        ee1 = history['agent1_ee'][frame]
        
        line1_shoulder.set_data([base1[0], elbow1[0]], [base1[1], elbow1[1]])
        line1_elbow.set_data([elbow1[0], ee1[0]], [elbow1[1], ee1[1]])
        point1_base.set_data([base1[0]], [base1[1]])
        point1_elbow.set_data([elbow1[0]], [elbow1[1]])
        point1_ee.set_data([ee1[0]], [ee1[1]])
        
        # Agent2
        base2 = history['agent2_base'][frame]
        elbow2 = history['agent2_elbow'][frame]
        ee2 = history['agent2_ee'][frame]
        
        line2_shoulder.set_data([base2[0], elbow2[0]], [base2[1], elbow2[1]])
        line2_elbow.set_data([elbow2[0], ee2[0]], [elbow2[1], ee2[1]])
        point2_base.set_data([base2[0]], [base2[1]])
        point2_elbow.set_data([elbow2[0]], [elbow2[1]])
        point2_ee.set_data([ee2[0]], [ee2[1]])
        
        # 軌跡
        trail_length = min(50, frame)
        ee1_trail = np.array([history['agent1_ee'][i][:2] for i in range(frame-trail_length, frame+1)])
        ee2_trail = np.array([history['agent2_ee'][i][:2] for i in range(frame-trail_length, frame+1)])
        
        if len(ee1_trail) > 0:
            trail1.set_data(ee1_trail[:, 0], ee1_trail[:, 1])
            trail2.set_data(ee2_trail[:, 0], ee2_trail[:, 1])
        
        # テキスト更新
        time_text.set_text(f'Time: {history["time"][frame]:.2f} s')
        
        q_deg = np.degrees(history['qpos'][frame])
        angle_text.set_text(f'Agent1: θ1={q_deg[0]:.1f}°, θ2={q_deg[1]:.1f}°\n'
                           f'Agent2: θ1={q_deg[2]:.1f}°, θ2={q_deg[3]:.1f}°')
        
        return (line1_shoulder, line1_elbow, point1_base, point1_elbow, point1_ee,
                line2_shoulder, line2_elbow, point2_base, point2_elbow, point2_ee,
                trail1, trail2, time_text, angle_text)
    
    anim = FuncAnimation(fig, animate, init_func=init, frames=len(history['time']),
                        interval=50, blit=True, repeat=True)
    
    return fig, anim, history


# テスト実行
if __name__ == "__main__":
    # モデル読み込み
    model = mujoco.MjModel.from_xml_path("arm_model/two_link_arms.xml")
    data = mujoco.MjData(model)
    
    # 初期姿勢設定
    if model.nkey > 0:
        # data.qpos[:] = model.key_qpos[0]
        data.qvel[:] = model.key_qvel[0]
    mujoco.mj_forward(model, data)
    
    print("=" * 70)
    print("2リンクアームの2D可視化")
    print("=" * 70)
    print()
    
    # 1. 初期姿勢のプロット
    print("1. 初期姿勢をプロット中...")
    fig1, ax1 = plot_arm_static(model, data, "Initial Pose (45°, 90°)")
    plt.savefig('arm_initial_pose.png', dpi=150, bbox_inches='tight')
    print("   → arm_initial_pose.png に保存しました")
    plt.close()
    
    # 2. 異なる姿勢のプロット
    print("\n2. 様々な姿勢をプロット中...")
    poses = [
        ([0, 0, 0, 0], "All joints at 0°"),
        ([np.pi/2, np.pi/2, np.pi/2, np.pi/2], "All joints at 90°"),
        ([np.pi/4, np.pi/4, -np.pi/4, -np.pi/4], "Mixed angles"),
    ]
    
    for i, (pose, title) in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        fig, ax = plot_arm_static(model, data, title)
        filename = f'arm_pose_{i+1}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"   → arm_pose_{i+1}.png に保存しました")
        plt.close()
    
    # 3. アニメーション（正弦波制御）
    print("\n3. アニメーションを生成中...")
    data.qpos[:] = model.key_qpos[0]
    data.qvel[:] = model.key_qvel[0]
    mujoco.mj_forward(model, data)
    
    def sine_control(t, data):
        """正弦波制御"""
        ctrl = np.zeros(4)
        ctrl[0] = 2.0 * np.sin(2 * np.pi * 0.5 * t)
        ctrl[1] = 2.0 * np.sin(2 * np.pi * 0.3 * t)
        ctrl[2] = 2.0 * np.sin(2 * np.pi * 0.5 * t + np.pi/2)
        ctrl[3] = 2.0 * np.sin(2 * np.pi * 0.3 * t + np.pi/2)
        return ctrl
    
    fig3, anim, history = animate_arm_simulation(model, data, 
                                                  simulation_steps=500,
                                                  control_func=sine_control)
    
    # GIFとして保存
    print("   アニメーションをGIFとして保存中...")
    anim.save('arm_animation.gif', writer='pillow', fps=20)
    print("   → arm_animation.gif に保存しました")
    plt.close()
    
    # 4. エンドエフェクタ軌跡のプロット
    print("\n4. エンドエフェクタ軌跡をプロット中...")
    fig4, ax4 = plt.subplots(figsize=(12, 8))
    
    ee1_trail = np.array([h[:2] for h in history['agent1_ee']])
    ee2_trail = np.array([h[:2] for h in history['agent2_ee']])
    
    ax4.plot(ee1_trail[:, 0], ee1_trail[:, 1], 'r-', linewidth=2, label='Agent1 EE Trajectory', alpha=0.7)
    ax4.plot(ee2_trail[:, 0], ee2_trail[:, 1], 'b-', linewidth=2, label='Agent2 EE Trajectory', alpha=0.7)
    ax4.plot(ee1_trail[0, 0], ee1_trail[0, 1], 'ro', markersize=10, label='Start')
    ax4.plot(ee2_trail[0, 0], ee2_trail[0, 1], 'bo', markersize=10)
    ax4.plot(ee1_trail[-1, 0], ee1_trail[-1, 1], 'r*', markersize=15, label='End')
    ax4.plot(ee2_trail[-1, 0], ee2_trail[-1, 1], 'b*', markersize=15)
    
    ax4.set_aspect('equal')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    ax4.set_xlabel('X [m]')
    ax4.set_ylabel('Y [m]')
    ax4.set_title('End Effector Trajectories')
    plt.savefig('arm_trajectories.png', dpi=150, bbox_inches='tight')
    print("   → arm_trajectories.png に保存しました")
    plt.close()
    
    print()
    print("=" * 70)
    print("✓ 全ての可視化が完了しました！")
    print("=" * 70)
    print("\n生成されたファイル:")
    print("  - arm_initial_pose.png     : 初期姿勢")
    print("  - arm_pose_1.png          : 姿勢1 (0°)")
    print("  - arm_pose_2.png          : 姿勢2 (90°)")
    print("  - arm_pose_3.png          : 姿勢3 (混合)")
    print("  - arm_animation.gif       : アニメーション")
    print("  - arm_trajectories.png    : エンドエフェクタ軌跡")