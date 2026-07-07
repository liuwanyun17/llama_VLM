import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import TimerAction, ExecuteProcess


def generate_launch_description():
    prompt = os.environ.get(
        "VLM_PROMPT",
        "快速用中文描述这张画面里这张卡片的图画内容，主要阐述和医疗有关的元素,10字左右",
    )

    vlm_node = Node(
        package="hobot_llamacpp",
        executable="hobot_llamacpp",
        name="llama_cpp_node",
        output="screen",
        parameters=[
            {
                "feed_type": 1,
                "pre_infer": 0,
                "model_file_name": "vit_model_int16.hbm",
                "llm_model_name": "Qwen2.5-0.5B-Instruct-Q4_0.gguf",
                "ros_img_sub_topic_name": "/aurora/rgb/image_raw",
                "ros_string_sub_topic_name": "/prompt_text",
            }
        ],
        arguments=["--ros-args", "--log-level", "error"],
    )

    # 等模型加载完后发 prompt
    pub_prompt = TimerAction(
        period=8.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    "ros2", "topic", "pub", "--once",
                    "/prompt_text", "std_msgs/msg/String",
                    f'{{data: "{prompt}"}}',
                ],
                output="screen",
            )
        ],
    )

    return LaunchDescription([vlm_node, pub_prompt])
