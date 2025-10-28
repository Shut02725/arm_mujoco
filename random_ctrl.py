import numpy as np
import mujoco
import mujoco.viewer
import os
import time

class MuJoCoArmViewer:
    def __init__(self, xml_path):
        """MuJoCo 2関節6筋アームモデルのビューア"""
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XMLファイルが見つかりません: {xml_path}")
        
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        
        # 制御パラメータ
        self.time = 0.0
        n_actuators = self.model.nu
        self.frequencies = np.random.uniform(0.2, 1.0, n_actuators)  # 各筋肉の周波数
        self.phases = np.random.uniform(0, 2*np.pi, n_actuators)     # 位相オフセット
        self.amplitudes = np.random.uniform(0.3, 0.7, n_actuators)  # 振幅
        self.base_levels = np.random.uniform(0.1, 0.3, n_actuators) # ベースレベル
        
        self.setup_model()
    
    def setup_model(self):
        """モデル初期化"""
        mujoco.mj_step(self.model, self.data)
        print(f"アクチュエータ数: {self.model.nu}")
        
        print("筋肉一覧:")
        for i in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            print(f"  {i}: {name} (freq: {self.frequencies[i]:.2f}Hz)")
        
        self.data.ctrl[:] = 0.0
    
    def generate_control(self):
        """滑らかな制御信号を生成"""
        control = np.zeros(self.model.nu)
        
        for i in range(self.model.nu):
            # メインの三角関数
            main_wave = np.sin(2 * np.pi * self.frequencies[i] * self.time + self.phases[i])
            
            # ゆっくりした変調
            slow_wave = 0.2 * np.sin(0.1 * self.time + i)
            
            # 制御値計算
            value = self.base_levels[i] + self.amplitudes[i] * main_wave + slow_wave
            control[i] = np.clip(value, 0.0, 1.0)
        
        return control
    
    def run(self):
        """シミュレーション実行"""
        print("\n=== MuJoCo 滑らかランダム制御 ===")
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
                
                # 制御信号生成・適用
                self.data.ctrl[:] = self.generate_control()
                
                # シミュレーション更新
                mujoco.mj_step(self.model, self.data)
                viewer.sync()


def main():
    """メイン関数"""
    try:
        print("MuJoCo 2関節6筋アームモデルを起動中...")
        
        # XMLファイルのパスを指定
        xml_path = r"C:\Users\hinos\master_research\tendon_arm\arm_model\2link_arm.xml"  # ここにあなたのXMLファイルのパスを設定
        
        # 存在確認
        if not os.path.exists(xml_path):
            print(f"エラー: XMLファイル '{xml_path}' が見つかりません")
            print("XMLファイルのパスを正しく設定してください")
            return
        
        # アプリケーション実行
        app = MuJoCoArmViewer(xml_path)
        app.run()
        
    except KeyboardInterrupt:
        print("\n終了します")
    except Exception as e:
        print(f"エラー: {e}")

if __name__ == "__main__":
    main()