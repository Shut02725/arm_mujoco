import numpy as np
import mujoco
import mujoco.viewer
import os
import time

class MuJoCoArmForceViewer:
    def __init__(self, xml_path):
        """MuJoCo 2関節6筋アームモデルのビューア（手先力制御付き）"""
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XMLファイルが見つかりません: {xml_path}")
        
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        # 手先の位置を取得するためのサイトID
        self.left_hand_site = None
        self.right_hand_site = None
        self.find_hand_sites()
        
        # 制御パラメータ
        self.time = 0.0
        self.setup_model()
    
    def find_hand_sites(self):
        """手先に対応するサイトを見つける"""
        # 左腕の手先（前腕の先端付近のサイト）
        try:
            self.left_hand_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s7L")
            print("左手先サイト: s7L")
        except:
            print("警告: 左手先サイトが見つかりません")
        
        # 右腕の手先
        try:
            self.right_hand_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "s7R")
            print("右手先サイト: s7R")
        except:
            print("警告: 右手先サイトが見つかりません")
    
    def setup_model(self):
        """モデル初期化"""
        mujoco.mj_step(self.model, self.data)
        print(f"アクチュエータ数: {self.model.nu}")
        print(f"サイト数: {self.model.nsite}")
        
        # ボディ情報を表示
        print("\nボディ一覧:")
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name:
                print(f"  {i}: {name}")
        
        self.data.ctrl[:] = 0.0
    
    def apply_site_force_method1(self, site_id, force_vector):
        """方法1: mj_applyFTを使用してサイトに力を適用"""
        if site_id is not None:
            # サイトが属するボディのIDを取得
            body_id = self.model.site_bodyid[site_id]
            
            # 力とトルク（3次元ベクトル）
            force = np.array(force_vector)  # [fx, fy, fz]
            torque = np.array([0.0, 0.0, 0.0])  # トルクは0
            
            # サイトに力を適用
            mujoco.mj_applyFT(
                self.model, self.data,
                force, torque,
                self.data.site_xpos[site_id],  # サイトの位置
                body_id,  # 正しいボディID
                self.data.qfrc_applied  # 適用される力
            )
    
    def apply_site_force_method2(self, site_id, force_vector):
        """方法2: データ構造に直接力を設定"""
        if site_id is not None:
            # サイトが属するボディのIDを取得
            body_id = self.model.site_bodyid[site_id]
            
            # ボディのqfrc_appliedに直接力を加える
            # 注意: これは簡略化された方法で、実際の力の伝達は複雑
            if body_id < len(self.data.qfrc_applied):
                # 力を関節空間に変換する必要がある（簡略化）
                # ここではサンプルとして直接設定
                pass
    
    def apply_xfrc_method(self, body_name, force_vector):
        """方法3: xfrcを使用してボディに外力を適用（より安全な代替手法）"""
        try:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            
            # 外力ベクトル [fx, fy, fz, tx, ty, tz]
            external_force = np.zeros(6)
            external_force[:3] = force_vector  # 力
            external_force[3:] = [0, 0, 0]    # トルク
            
            # ボディに外力を適用
            self.data.xfrc_applied[body_id] = external_force
            return True
            
        except Exception as e:
            print(f"ボディ '{body_name}' に力を適用できません: {e}")
            return False
    
    def get_hand_positions(self):
        """手先の位置を取得"""
        positions = {}
        
        if self.left_hand_site is not None:
            positions['left'] = self.data.site_xpos[self.left_hand_site].copy()
        
        if self.right_hand_site is not None:
            positions['right'] = self.data.site_xpos[self.right_hand_site].copy()
        
        return positions
    
    def generate_time_varying_forces(self):
        """時間変化する力を生成"""
        # 例: 正弦波的な力
        left_force = [
            0.5 * np.sin(0.5 * self.time),      # x方向
            0.3 * np.cos(0.7 * self.time),      # y方向
            0.2 * np.sin(0.3 * self.time)       # z方向
        ]
        
        right_force = [
            0.4 * np.cos(0.6 * self.time),      # x方向
            -0.3 * np.sin(0.4 * self.time),     # y方向
            0.1 * np.cos(0.8 * self.time)       # z方向
        ]
        
        return left_force, right_force
    
    def run(self):
        """シミュレーション実行"""
        print("\n=== MuJoCo 手先力制御デモ ===")
        print("手先に時間変化する力を適用します")
        print("ESCで終了, スペースで一時停止")
        
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            # カメラ設定
            viewer.cam.distance = 4.0
            viewer.cam.azimuth = 45
            viewer.cam.elevation = -10
            viewer.cam.lookat[:] = [0.0, 0, 0]
            
            start_time = time.time()
            
            while viewer.is_running():
                self.time = time.time() - start_time
                
                # 外力をリセット
                self.data.xfrc_applied[:] = 0
                self.data.qfrc_applied[:] = 0
                
                # 時間変化する力を生成
                left_force, right_force = self.generate_time_varying_forces()
                
                # 方法1: サイトに力を適用（推奨）
                try:
                    self.apply_site_force_method1(self.left_hand_site, left_force)
                    self.apply_site_force_method1(self.right_hand_site, right_force)
                except Exception as e:
                    # エラーが発生した場合は代替手法を使用
                    print(f"mj_applyFTでエラー: {e}")
                    print("代替手法（xfrc_applied）を使用します")
                    self.apply_xfrc_method("forearm_L", left_force)
                    self.apply_xfrc_method("forearm_R", right_force)
                
                # 手先位置を取得
                positions = self.get_hand_positions()
                
                # 筋肉制御（軽い制御を維持）
                # for i in range(self.model.nu):
                #     self.data.ctrl[i] = 0.1 + 0.1 * np.sin(0.5 * self.time + i)
                
                # シミュレーション更新
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                
                # 5秒ごとに情報表示
                if int(self.time) % 5 == 0 and abs(self.time - int(self.time)) < 0.01:
                    print(f"時間: {self.time:.1f}s")
                    print(f"  左手力: [{left_force[0]:.2f}, {left_force[1]:.2f}, {left_force[2]:.2f}]")
                    print(f"  右手力: [{right_force[0]:.2f}, {right_force[1]:.2f}, {right_force[2]:.2f}]")
                    if 'left' in positions:
                        print(f"  左手位置: [{positions['left'][0]:.2f}, {positions['left'][1]:.2f}, {positions['left'][2]:.2f}]")
                    if 'right' in positions:
                        print(f"  右手位置: [{positions['right'][0]:.2f}, {positions['right'][1]:.2f}, {positions['right'][2]:.2f}]")


class ForceControlExamples:
    """様々な力制御の例"""
    
    @staticmethod
    def constant_force_example():
        """定数力の例"""
        return [1.0, 0.0, 0.0]  # x方向に1Nの力
    
    @staticmethod
    def sinusoidal_force_example(time, frequency=1.0, amplitude=1.0):
        """正弦波力の例"""
        return [
            amplitude * np.sin(2 * np.pi * frequency * time),
            0.0,
            0.0
        ]
    
    @staticmethod
    def circular_force_example(time, radius=1.0, frequency=0.5):
        """円運動を誘発する力の例"""
        angle = 2 * np.pi * frequency * time
        return [
            radius * np.cos(angle),
            radius * np.sin(angle),
            0.0
        ]
    
    @staticmethod
    def step_force_example(time, step_time=5.0, force_magnitude=2.0):
        """ステップ力の例"""
        if time % step_time < step_time / 2:
            return [force_magnitude, 0.0, 0.0]
        else:
            return [-force_magnitude, 0.0, 0.0]

def main():
    """メイン関数"""
    try:
        print("MuJoCo 手先力制御デモを起動中...")
        
        # XMLファイルのパスを指定
        xml_path = r"C:\Users\hinos\master_research\tendon_arm\arm_model\2link_arm.xml"  # あなたのXMLファイルのパスに変更
        
        if not os.path.exists(xml_path):
            print(f"エラー: XMLファイル '{xml_path}' が見つかりません")
            print("XMLファイルのパスを正しく設定してください")
            return
        
        # アプリケーション実行
        app = MuJoCoArmForceViewer(xml_path)
        app.run()
        
    except KeyboardInterrupt:
        print("\n終了します")
    except Exception as e:
        print(f"エラー: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()