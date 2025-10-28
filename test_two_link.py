import mujoco
import mujoco.viewer
import numpy as np
import time

def test_two_link_arms():
    """
    2リンクアームのMuJoCoモデルをテストするスクリプト
    """
    # XMLファイルの読み込み
    xml_path = "two_link_arms.xml"
    
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"エラー: XMLファイルの読み込みに失敗しました: {e}")
        return
    
    print("=" * 60)
    print("2リンクアームモデルのテスト")
    print("=" * 60)
    print(f"自由度数: {model.nv}")
    print(f"アクチュエータ数: {model.nu}")
    print(f"ボディ数: {model.nbody}")
    print(f"関節数: {model.njnt}")
    print()
    
    # 関節名の表示
    print("関節名:")
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        print(f"  {i}: {joint_name}")
    print()
    
    # アクチュエータ名の表示
    print("アクチュエータ名:")
    for i in range(model.nu):
        actuator_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        print(f"  {i}: {actuator_name}")
    print()
    
    # 初期状態の表示
    mujoco.mj_forward(model, data)
    print(f"初期関節角度 [rad]: {data.qpos}")
    print(f"初期関節角度 [deg]: {np.degrees(data.qpos)}")
    print()
    
    # シミュレーション設定
    simulation_time = 10.0  # 秒
    control_mode = "sine"  # "sine", "step", "zero"のいずれか
    
    print(f"制御モード: {control_mode}")
    print(f"シミュレーション時間: {simulation_time}秒")
    print()
    print("ビューワーを起動中...")
    print("  - マウスドラッグ: 視点回転")
    print("  - マウスホイール: ズーム")
    print("  - 右クリック+ドラッグ: 視点移動")
    print("  - スペースキー: 一時停止/再開")
    print("  - ESC または ビューワーを閉じる: 終了")
    print()
    
    # ビューワーで実行
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        
        while viewer.is_running() and (time.time() - start_time) < simulation_time:
            step_start = time.time()
            
            # 制御入力の計算
            current_time = time.time() - start_time
            
            if control_mode == "sine":
                # 正弦波制御（各アームを独立に動かす）
                freq1 = 0.5  # Hz
                freq2 = 0.3  # Hz
                amplitude = 2.0  # トルク振幅
                
                data.ctrl[0] = amplitude * np.sin(2 * np.pi * freq1 * current_time)  # Agent1 shoulder
                data.ctrl[1] = amplitude * np.sin(2 * np.pi * freq2 * current_time)  # Agent1 elbow
                data.ctrl[2] = amplitude * np.sin(2 * np.pi * freq1 * current_time + np.pi/2)  # Agent2 shoulder
                data.ctrl[3] = amplitude * np.sin(2 * np.pi * freq2 * current_time + np.pi/2)  # Agent2 elbow
                
            elif control_mode == "step":
                # ステップ制御（2秒ごとに変更）
                if int(current_time / 2) % 2 == 0:
                    data.ctrl[:] = [1.0, -1.0, -1.0, 1.0]
                else:
                    data.ctrl[:] = [-1.0, 1.0, 1.0, -1.0]
                    
            else:  # "zero"
                # トルクなし（重力のみ）
                data.ctrl[:] = 0.0
            
            # シミュレーションステップ
            mujoco.mj_step(model, data)
            
            # ビューワーの更新
            viewer.sync()
            
            # リアルタイム実行のための待機
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
    
    print()
    print("シミュレーション終了")
    print(f"最終関節角度 [rad]: {data.qpos}")
    print(f"最終関節角度 [deg]: {np.degrees(data.qpos)}")
    print(f"最終関節角速度 [rad/s]: {data.qvel}")


def test_forward_kinematics():
    """
    順運動学のテスト（エンドエフェクタ位置の計算）
    """
    xml_path = "arm_model/two_link_arms.xml"
    
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
    except Exception as e:
        print(f"エラー: {e}")
        return
    
    print()
    print("=" * 60)
    print("順運動学のテスト")
    print("=" * 60)
    
    # エンドエフェクタのボディIDを取得
    agent1_ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent1_endeffector")
    agent2_ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "agent2_endeffector")
    
    # 初期状態での順運動学
    mujoco.mj_forward(model, data)
    
    agent1_ee_pos = data.xpos[agent1_ee_id]
    agent2_ee_pos = data.xpos[agent2_ee_id]
    
    print(f"\n初期状態でのエンドエフェクタ位置:")
    print(f"  Agent1: {agent1_ee_pos}")
    print(f"  Agent2: {agent2_ee_pos}")
    
    # いくつかの関節角度でテスト
    test_angles = [
        [0, 0, 0, 0],
        [np.pi/4, np.pi/2, np.pi/4, np.pi/2],
        [np.pi/2, np.pi/2, np.pi/2, np.pi/2],
    ]
    
    print("\n様々な関節角度でのエンドエフェクタ位置:")
    for angles in test_angles:
        data.qpos[:] = angles
        mujoco.mj_forward(model, data)
        
        agent1_ee_pos = data.xpos[agent1_ee_id]
        agent2_ee_pos = data.xpos[agent2_ee_id]
        
        print(f"\n  関節角度 [deg]: {np.degrees(angles)}")
        print(f"    Agent1 EE位置: [{agent1_ee_pos[0]:.3f}, {agent1_ee_pos[1]:.3f}, {agent1_ee_pos[2]:.3f}]")
        print(f"    Agent2 EE位置: [{agent2_ee_pos[0]:.3f}, {agent2_ee_pos[1]:.3f}, {agent2_ee_pos[2]:.3f}]")


if __name__ == "__main__":
    # メインのシミュレーションテスト
    test_two_link_arms()
    
    # 順運動学のテスト
    test_forward_kinematics()
