from setuptools import find_packages, setup

package_name = 'deskbot_chat'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name, ['requirements.txt']),
    ],
    install_requires=['setuptools', 'pydantic-ai-slim[xai]>=2.0'],
    zip_safe=True,
    maintainer='kvpendergast',
    maintainer_email='8241296+kvpendergast@users.noreply.github.com',
    description='Terminal stand-in and model-agnostic PydanticAI brain for Deskbot text chat.',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
        'openai': [
            'pydantic-ai-slim[openai]>=2.0',
        ],
        'anthropic': [
            'pydantic-ai-slim[anthropic]>=2.0',
        ],
        'google': [
            'pydantic-ai-slim[google]>=2.0',
        ],
        'openrouter': [
            'pydantic-ai-slim[openrouter]>=2.0',
        ],
        'ollama': [
            'pydantic-ai-slim[openai]>=2.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'terminal_node = deskbot_chat.terminal_node:main',
            'brain_node = deskbot_chat.brain_node:main',
        ],
    },
)
