import numpy as np
import mujoco
import mujoco.viewer
import os
import time

class MuJoCoArmSpringDamperViewer:
    def __init__(self, xml_path):
        """MuJoCo 2関節6筋アームモデルのビューア（手先バネダンパ制御付き）"""
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XMLファイルが見つかりません: {xml_path}")
        
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        # 手先のサイトID
        self.left_hand_site = None
        self.right_hand_site = None
        self.find_hand_sites()
        
        # バネダンパパラメータ
        self.spring_constant = 50.0   # バネ定数 [N/m]
        self.damping_constant = 5.0   # ダンパ定数 [N·s/m]
        
        # 初期位置と前フレームの位置（速度計算用）
        self.initial_positions = {}
        self.previous_positions = {}
        self.previous_time = 0.0
        
        # 制御パラメータ
        self.time = 0.0
        self.setup_model()
    
    def find_hand_sites(self):
        """手先に対応するサイトを見つける"""
        try:
            self.left_hand_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s7L")
            print("左手先サイト: s7L")
        except:
            print("警告: 左手先サイトが見つかりません")
        
        try:
            self.right_hand_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s7R")
            print("右手先サイト: s7R")
        except:
            print("警告: 右手先サイトが見つかりません")
    
    def setup_model(self):
        """モデル初期化"""
        mujoco.mj_step(self.model, self.data)
        print(f"アクチュエータ数: {self.model.nu}")
        
        # 初期位置を記録
        self.record_initial_positions()
        
        # バネダンパパラメータを表示
        print(f"\nバネダンパパラメータ:")
        print(f"  バネ定数: {self.spring_constant} N/m")
        print(f"  ダンパ定数: {self.damping_constant} N·s/m")
        
        self.data.ctrl[:] = 0.0
    
    def record_initial_positions(self):
        """初期位置を記録（両腕の手先位置を同じ基準位置とする）"""
        if self.left_hand_site is not None:
            left_pos = self.data.site_xpos[self.left_hand_site].copy()
            self.initial_positions['left'] = left_pos
            self.previous_positions['left'] = left_pos
            print(f"左手先初期位置: [{left_pos[0]:.3f}, {left_pos[1]:.3f}, {left_pos[2]:.3f}]")
        
        if self.right_hand_site is not None:
            right_pos = self.data.site_xpos[self.right_hand_site].copy()
            self.initial_positions['right'] = right_pos
            self.previous_positions['right'] = right_pos
            print(f"右手先初期位置: [{right_pos[0]:.3f}, {right_pos[1]:.3f}, {right_pos[2]:.3f}]")
        
        # 両腕の基準位置を同じにする（左腕の初期位置を基準とする）
        if 'left' in self.initial_positions and 'right' in self.initial_positions:
            # 左腕の初期位置を基準位置として設定
            reference_position = self.initial_positions['left'].copy()
            self.initial_positions['left'] = reference_position
            self.initial_positions['right'] = reference_position
            print(f"共通基準位置: [{reference_position[0]:.3f}, {reference_position[1]:.3f}, {reference_position[2]:.3f}]")
    
    def apply_site_force_safe(self, site_id, force_vector):
        """安全な力適用（エラー時は代替手法を使用）"""
        if site_id is None:
            return False
        
        try:
            # 方法1: mj_applyFTを使用
            body_id = self.model.site_bodyid[site_id]
            force = np.array(force_vector)
            torque = np.array([0.0, 0.0, 0.0])
            
            mujoco.mj_applyFT(
                self.model, self.data,
                force, torque,
                self.data.site_xpos[site_id],
                body_id,
                self.data.qfrc_applied
            )
            return True
            
        except Exception:
            # 方法2: 代替手法（xfrc_applied）
            try:
                body_id = self.model.site_bodyid[site_id]
                body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                if body_name:
                    external_force = np.zeros(6)
                    external_force[:3] = force_vector
                    self.data.xfrc_applied[body_id] = external_force
                    return True
            except Exception:
                pass
        
        return False
    
    def calculate_spring_damper_force(self, current_pos, initial_pos, previous_pos, dt):
        """バネダンパ力を計算"""
        # 変位（現在位置 - 初期位置）
        displacement = current_pos - initial_pos
        
        # 速度（現在位置 - 前フレーム位置）/ 時間間隔
        if dt > 0:
            velocity = (current_pos - previous_pos) / dt
        else:
            velocity = np.zeros(3)
        
        # バネ力: F_spring = -k * x （復元力）
        spring_force = -self.spring_constant * displacement
        
        # ダンパ力: F_damper = -c * v （速度に比例する抵抗力）
        damper_force = -self.damping_constant * velocity
        
        # 総力
        total_force = spring_force + damper_force
        
        return total_force, displacement, velocity
    
    def get_current_positions(self):
        """現在の手先位置を取得"""
        positions = {}
        
        if self.left_hand_site is not None:
            positions['left'] = self.data.site_xpos[self.left_hand_site].copy()
        
        if self.right_hand_site is not None:
            positions['right'] = self.data.site_xpos[self.right_hand_site].copy()
        
        return positions
    
    def update_spring_damper_forces(self, dt):
        """バネダンパ力を更新"""
        current_positions = self.get_current_positions()
        forces = {}
        displacements = {}
        velocities = {}
        
        for arm in ['left', 'right']:
            if (arm in current_positions and 
                arm in self.initial_positions and 
                arm in self.previous_positions):
                
                current_pos = current_positions[arm]
                initial_pos = self.initial_positions[arm]
                previous_pos = self.previous_positions[arm]
                
                # バネダンパ力を計算
                force, displacement, velocity = self.calculate_spring_damper_force(
                    current_pos, initial_pos, previous_pos, dt
                )
                
                forces[arm] = force
                displacements[arm] = displacement
                velocities[arm] = velocity
                
                # 力を適用
                site_id = self.left_hand_site if arm == 'left' else self.right_hand_site
                self.apply_site_force_safe(site_id, force)
                
                # 前フレームの位置を更新
                self.previous_positions[arm] = current_pos.copy()
        
        return forces, displacements, velocities
    
    def generate_basic_muscle_control(self):
        """基本的な筋肉制御（軽い動きを維持）"""
        for i in range(self.model.nu):
            # 非常に弱い制御（バネダンパ力の効果を見やすくするため）
            self.data.ctrl[i] = 0.05 + 0.05 * np.sin(0.2 * self.time + i)
    
    def run(self):
        """シミュレーション実行"""
        print("\n=== MuJoCo 手先バネダンパ制御デモ ===")
        print("手先に変位に応じたバネダンパ力を適用します")
        print("ESCで終了, スペースで一時停止")
        print("両腕の手先は同じ基準位置からの変位に応じて力が発生します")
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            # カメラ設定
            viewer.cam.distance = 4.0
            viewer.cam.azimuth = 45
            viewer.cam.elevation = -10
            viewer.cam.lookat[:] = [0.0, 0, 0]
            
            start_time = time.time()
            self.previous_time = start_time
            
            while viewer.is_running():
                current_real_time = time.time()
                self.time = current_real_time - start_time
                dt = current_real_time - self.previous_time
                
                # 外力をリセット
                self.data.xfrc_applied[:] = 0
                self.data.qfrc_applied[:] = 0
                
                # バネダンパ力を更新
                forces, displacements, velocities = self.update_spring_damper_forces(dt)
                
                # 基本的な筋肉制御
                self.generate_basic_muscle_control()
                
                # シミュレーション更新
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                
                self.previous_time = current_real_time
                
                # 3秒ごとに詳細情報表示
                if int(self.time) % 3 == 0 and abs(self.time - int(self.time)) < 0.01:
                    print(f"\n時間: {self.time:.1f}s")
                    for arm in ['left', 'right']:
                        if arm in forces:
                            f = forces[arm]
                            d = displacements[arm]
                            v = velocities[arm]
                            print(f"  {arm}腕:")
                            print(f"    変位: [{d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f}] m")
                            print(f"    速度: [{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}] m/s")
                            print(f"    力  : [{f[0]:.2f}, {f[1]:.2f}, {f[2]:.2f}] N")


def main():
    """メイン関数"""
    try:
        print("MuJoCo 手先バネダンパ制御デモを起動中...")
        
        # XMLファイルのパスを指定
        xml_path = r"C:\Users\hinos\master_research\tendon_arm\arm_model\2link_arm.xml"  # あなたのXMLファイルのパスに変更
        
        if not os.path.exists(xml_path):
            print(f"エラー: XMLファイル '{xml_path}' が見つかりません")
            print("XMLファイルのパスを正しく設定してください")
            return
        
        # アプリケーション実行
        app = MuJoCoArmSpringDamperViewer(xml_path)
        app.run()
        
    except KeyboardInterrupt:
        print("\n終了します")
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()