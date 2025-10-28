import numpy as np
import mujoco
import mujoco.viewer
import os

class MuJoCoArmViewer:
    def __init__(self, xml_path):
        """MuJoCo 2関節6筋アームモデルのビューア"""
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XMLファイルが見つかりません: {xml_path}")
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        self.setup_model()
    
    def setup_model(self):
        """MuJoCoモデルを初期化"""
        try:
            # 初期ポーズを設定
            mujoco.mj_step(self.model, self.data)
            
            print("MuJoCoモデルが正常に読み込まれました")
            print(f"ボディ数: {self.model.nbody}")
            print(f"関節数: {self.model.njnt}")
            print(f"アクチュエータ数: {self.model.nu}")
            
            # ボディ一覧を表示
            print("ボディ一覧:")
            for i in range(self.model.nbody):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
                if name:
                    print(f"  {i}: {name}")
            
            print("筋肉一覧:")
            for i in range(self.model.nu):
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                print(f"  {i:2d}: {name}")
            
            # 初期制御値を設定（すべて0）
            self.data.ctrl[:] = 0.0
            
        except Exception as e:
            print(f"MuJoCoモデルの読み込みエラー: {e}")
            raise
    
    def print_controls_info(self):
        """制御方法の説明を表示"""
        print("\n" + "="*60)
        print("MuJoCo 2関節6筋アームモデル")
        print("="*60)
        print("筋肉制御:")
        print("  SF : 肩屈筋")
        print("  SE : 肩伸筋")
        print("  EF : 肘屈筋")
        print("  EE : 肘伸筋")
        print("  BF : 複関節屈筋")
        print("  BE : 複関節伸筋")
        print()
        print("MuJoCoビューア操作:")
        print("  右クリック + ドラッグ : 視点回転")
        print("  左クリック + ドラッグ : 視点移動")
        print("  スクロール           : ズーム")
        print("  スペース             : 一時停止/再開")
        print("  Ctrl+R               : リセット")
        print()
        print("筋肉制御:")
        print("  Ctrl+A               : アクチュエータパネル表示")
        print("  (右パネルで各筋肉の制御値を調整可能)")
        print("="*60)
    
    def run(self):
        """ビューアを起動してシミュレーションを実行"""
        self.print_controls_info()
        
        # MuJoCoビューアを起動
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            # ビューアの初期設定
            viewer.cam.distance = 4.0
            viewer.cam.azimuth = 45
            viewer.cam.elevation = -10
            viewer.cam.lookat[:] = [0.5, 0, 0]
            
            print("MuJoCoビューアが起動しました")
            print("Ctrl+A でアクチュエータ制御パネルを表示できます")
            
            # シミュレーションループ
            while viewer.is_running():
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
    
    def cleanup(self):
        """リソースのクリーンアップ"""
        # 外部ファイルを消さないので何もしない
        pass


def main():
    """メイン関数"""
    try:
        print("MuJoCo 2関節6筋アームモデルを起動中...")
        
        # MuJoCoのバージョン確認
        print(f"MuJoCo version: {mujoco.__version__}")
        
        # 外部XMLファイルのパスを指定
        xml_path = r"C:\Users\hinos\master_research\tendon_arm\arm_model\2link_arm.xml"
        
        # アプリケーションを作成・実行
        app = MuJoCoArmViewer(xml_path)
        
        try:
            app.run()
        except KeyboardInterrupt:
            print("\nKeyboard interrupt - 終了します")
        finally:
            app.cleanup()
            print("アプリケーションを終了しました")
        
    except ImportError as e:
        print(f"必要なライブラリがインストールされていません: {e}")
        print("以下のコマンドでインストールしてください:")
        print("pip install mujoco")
    
    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
